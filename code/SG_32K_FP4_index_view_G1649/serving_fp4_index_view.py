"""Keep a persistent BF16 view of the Decode C2 FP4 index pool."""

from contextlib import nullcontext
from functools import wraps
from hashlib import sha256
import inspect
import json
from pathlib import Path

import torch

from update_fp4_index_view import update_index_view


C2_RATIO = 2
PAGE_SLOTS = 64
INDEX_HEAD_DIM = 128


class C2IndexView:
    def __init__(self, index_pool, memory_type):
        packed_layers = index_pool.index_k_with_scale_buffer
        assert packed_layers and index_pool.page_size == PAGE_SLOTS and index_pool.start_layer == 0
        assert all(packed.ndim == 2 and packed.shape[1] == PAGE_SLOTS * 68
                   and packed.dtype == torch.uint8 for packed in packed_layers)
        self.packed_layers = tuple(packed_layers)
        with index_pool.memory_saver_adapter.region(memory_type):
            context = (torch.cuda.use_mem_pool(index_pool.custom_mem_pool)
                       if index_pool.custom_mem_pool else nullcontext())
            with context:
                self.expanded_layers = tuple(
                    torch.zeros((packed.shape[0], PAGE_SLOTS, 1, INDEX_HEAD_DIM),
                                device=packed.device, dtype=torch.bfloat16)
                    for packed in packed_layers
                )

    def publish_layer(self, local_layer_id, slots):
        update_index_view(self.packed_layers[local_layer_id],
                          self.expanded_layers[local_layer_id], slots, PAGE_SLOTS)

    def publish_prebuilt(self, req_to_token, requests):
        for req in requests:
            committed = req.kv.kv_committed_len
            assert 0 <= committed <= req_to_token.shape[1]
            last_pair_end = committed // C2_RATIO * C2_RATIO
            # C2 index reads token-table columns 0, 2, ... and maps each full
            # physical slot to the compressed pool. An unpaired tail is written
            # by the regular Decode path when its pair becomes available.
            full_slots = req_to_token[req.kv.req_pool_idx, :last_pair_end:C2_RATIO]
            compressed = full_slots.floor_divide(C2_RATIO).contiguous()
            for local_layer_id in range(len(self.packed_layers)):
                self.publish_layer(local_layer_id, compressed)


def published_view(kv_pool, model_layer_id, packed):
    view = getattr(kv_pool, '_g1649_c2_index_view', None)
    if view is None:
        return None
    ratio, local_layer_id, _ = kv_pool.layer_mapping[model_layer_id]
    assert ratio == C2_RATIO and packed is view.packed_layers[local_layer_id]
    return view.expanded_layers[local_layer_id]


def install(root):
    from lowratio_pool import LowRatioNPUTokenToKVPool
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import GPU_MEMORY_TYPE_KV_CACHE

    pool_cls = LowRatioNPUTokenToKVPool
    scheduler_cls = SchedulerDisaggregationDecodeMixin
    assert not hasattr(pool_cls, '_g1649_c2_hooks_installed')
    init_pools = pool_cls._init_compressed_pools
    store_fp4 = pool_cls.set_index_k_fp4
    get_prebuilt = scheduler_cls._get_new_prebuilt_batch
    pins = json.loads((root/'g1649_serving_source_pins.json').read_bytes())
    functions = {'init_pools': init_pools, 'store_fp4': store_fp4, 'get_prebuilt': get_prebuilt}
    for name, func in functions.items():
        source = Path(inspect.getsourcefile(func))
        assert sha256(source.read_bytes()).hexdigest() == pins[name], name

    @wraps(init_pools)
    def init_with_view(self, *args, **kwargs):
        result = init_pools(self, *args, **kwargs)
        index_pool = self.index_pools.get(C2_RATIO)
        if index_pool is not None:
            self._g1649_c2_index_view = C2IndexView(index_pool, GPU_MEMORY_TYPE_KV_CACHE)
        return result

    @wraps(store_fp4)
    def store_with_view(self, layer_id, loc, cache_k):
        result = store_fp4(self, layer_id, loc, cache_k)
        ratio, local_layer_id, _ = self.layer_mapping[layer_id]
        if ratio == C2_RATIO:
            # Slot zero is reserved for padding. Drop it from the increment so
            # padded graph lanes do not publish the same destination.
            slots = loc.reshape(-1)
            slots = slots.masked_fill(slots == 0, -1).contiguous()
            self._g1649_c2_index_view.publish_layer(local_layer_id, slots)
        return result

    @wraps(get_prebuilt)
    def prebuilt_with_view(self, running_batch):
        batch = get_prebuilt(self, running_batch)
        if batch is not None:
            kv_pool = self.token_to_kv_pool_allocator.get_kvcache()
            view = getattr(kv_pool, '_g1649_c2_index_view', None)
            if view is not None:
                # The original method waits for ready transfer/restore data and
                # orders this batch after the old forward on overlapping runs.
                context = (torch.cuda.stream(self.schedule_stream)
                           if self.enable_overlap else nullcontext())
                with context:
                    view.publish_prebuilt(self.req_to_token_pool.req_to_token, batch.reqs)
        return batch

    pool_cls._init_compressed_pools = init_with_view
    pool_cls.set_index_k_fp4 = store_with_view
    scheduler_cls._get_new_prebuilt_batch = prebuilt_with_view
    pool_cls._g1649_c2_hooks_installed = True
