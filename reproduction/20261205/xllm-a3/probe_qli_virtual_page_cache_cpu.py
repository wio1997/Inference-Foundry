"""Verify that reference QLI candidate rewrites invalidate the forward cache."""

import json
import sys
from types import SimpleNamespace

import torch

import qli_virtual_pages as module


class NativeStub:
    def __init__(self):
        self.metadata_count = 0
        self.score_count = 0

    def qli_metadata(self, *args, **kwargs):
        self.metadata_count += 1
        return kwargs["seqused_k"]

    def qli(self, q, key, weights, q_scale, key_scale, *args, **kwargs):
        self.score_count += 1
        assert q.shape[-1] == key.shape[-1] == 128
        assert key.shape[1] == 16 and key_scale.shape[:2] == key.shape[:2]
        assert kwargs["candidate_topk_index"].dtype == torch.int32
        return torch.zeros((q.size(0), 1, 512), dtype=torch.int32), None, None


def main():
    torch.set_num_threads(1)
    sys.modules["sglang_qli_restore_virtual_indices"] = SimpleNamespace(
        restore_virtual_indices=lambda indices, logical: indices
    )
    module._VIRTUAL_ENABLED = True
    plan = SimpleNamespace(ratio=1, causal_end=196608, rows=8, total_rows=8, start=0, end=8)
    native = NativeStub()
    partition = SimpleNamespace(plan=plan, bindings=native)
    cache = module.VirtualPageReuse()
    q = torch.empty((8, 32, 128), dtype=torch.int8)
    q_scale = torch.empty((8, 32), dtype=torch.float16)
    weights = torch.empty_like(q_scale)
    key = torch.empty((1536, 128, 1, 128), dtype=torch.int8)
    scale = torch.empty((1536, 128, 1, 1), dtype=torch.float16)
    candidates = torch.arange(2048, dtype=torch.int32).view(1, 1, -1).repeat(8,1,1)
    table = torch.arange(1536, dtype=torch.int32)[None, :]

    assert cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512) is None
    cache.observe_source(1)
    cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512)
    cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512)
    assert native.metadata_count == 1 and native.score_count == 2
    previous = cache.cached[2].virtual_candidates.clone()
    candidates.fill_(1234)
    cache.observe_source(1)
    cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512)
    assert native.metadata_count == 2 and not torch.equal(previous, cache.cached[2].virtual_candidates)
    cache.score(partition, q, q_scale, weights, key, scale, table.clone(), candidates, 2048,8,512)
    assert native.metadata_count == 3
    cache.observe_source(2)
    assert cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512) is None
    assert cache.cached is None
    cache.observe_source(1)
    plan.causal_end = 32768
    assert cache.score(partition, q, q_scale, weights, key, scale, table, candidates, 2048,8,512) is None
    print(json.dumps({"cold_metadata_builds":native.metadata_count,"native_stub_calls":native.score_count,
                      "cache_reused_by_consumer":True,"producer_write_invalidates_in_place_buffer":True,
                      "different_page_table_invalidates_cache":True,"another_ratio_resets_forward_state":True,
                      "shorter_context_uses_existing_path":True}), flush=True)


if __name__ == "__main__":
    main()
