"""SGLang V4.1 A3 eager Prefill tail metadata and SWA cache access."""

from copy import copy
import logging

import torch

from a3_swa_tail_geometry import plan_tail
from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail, late_layer_whole_extend
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)


class A3SwaTailMixin:
    def _a3_init_tail(self, model_runner):
        self._a3_tail_enabled = self._v41_enabled and bool(get_exec().features.enable_decoder_swa_bounded_replay)
        algorithm = model_runner.spec_algorithm
        self._a3_tail_dspark = algorithm is not None and algorithm.is_dspark()
        self.tail_forward_metadata = None
        self.tail_source_kv_layer_id = None
        self._a3_tail_batch = None
        self._a3_tail_building = False
        self._a3_tail_active = False
        self._a3_tail_eager_buffer = None
        self._a3_tail_logged = False

    def _a3_tail_geometry(self, forward_batch):
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or forward_batch.extend_seq_lens_cpu is None:
            raise ValueError("A3 bounded replay needs the CPU sequence and extend lengths")
        whole = late_layer_whole_extend(forward_batch, dspark=self._a3_tail_dspark)
        return plan_tail(forward_batch.extend_seq_lens_cpu, seq_lens_cpu.tolist(), whole,
                         tail_rows=self._dsv4_sliding_window_size)

    def late_layer_num_tokens(self, forward_batch):
        if not self._a3_tail_enabled:
            return None
        if not forward_batch.forward_mode.is_extend_without_speculative():
            # Every target rank participates in the same attention-DP exchange.
            return int(forward_batch.input_ids.shape[0])
        return sum(self._a3_tail_geometry(forward_batch).query_lengths)

    def _a3_refresh_tail(self, forward_batch, bindings):
        self.tail_forward_metadata = None
        self._a3_tail_batch = None
        self.tail_source_kv_layer_id = None
        if not self._a3_tail_enabled or not forward_batch.forward_mode.is_extend_without_speculative():
            return
        if self.graph_mode or forward_batch.encoder_swa_replay or forward_batch.attn_cp_metadata is not None:
            raise RuntimeError("A3 bounded replay requires eager non-CP Prefill with ordinary encoder caching")
        full = self.forward_metadata
        plan = self._a3_tail_geometry(forward_batch)
        seq_lens = forward_batch.seq_lens_cpu.tolist()
        device = forward_batch.positions.device
        window = self._dsv4_sliding_window_size
        offsets_cpu = torch.tensor(plan.query_offsets, dtype=torch.int32)
        offsets = offsets_cpu.to(device)
        lengths = torch.tensor(plan.query_lengths, dtype=torch.int32, device=device)
        out_cache_loc = plan.take_rows(forward_batch.out_cache_loc)
        positions = plan.take_rows(forward_batch.positions)
        swa = self.token_to_kv_pool
        page_size = swa.get_swa_buffer(self._v41_kv_sources[0]).shape[1]
        rebased = plan.rebase_swa(seq_lens, full.swa_page_table, window=window, page_size=page_size)
        token_indices = plan.take_rows(torch.arange(sum(forward_batch.extend_seq_lens_cpu), device=device))
        tail = LateLayerTail(
            token_indices=token_indices, positions=positions,
            extend_seq_lens=lengths, extend_seq_lens_cpu=list(plan.query_lengths),
            swa_out_cache_loc=swa.translate_loc_from_full_to_swa(out_cache_loc).to(torch.int64),
            contiguous_start=plan.source_ranges[0][0] if len(plan.source_ranges) == 1 else None,
        )
        batch = copy(forward_batch)
        batch.positions = positions
        batch.out_cache_loc = out_cache_loc
        batch.extend_num_tokens = positions.shape[0]
        batch.extend_seq_lens = lengths
        batch.extend_seq_lens_cpu = list(plan.query_lengths)
        batch.extend_start_loc = offsets[:-1]
        batch.extend_prefix_lens = batch.seq_lens - lengths
        batch.extend_prefix_lens_cpu = [seq - n for seq, n in zip(seq_lens, plan.query_lengths)]

        metadata = copy(full)
        metadata.v41 = None
        metadata.late_layer_tail = tail
        metadata.a3_swa_rebase = rebased
        metadata.swa_page_table = rebased.block_table
        metadata.actual_seq_lengths_q = offsets[1:]
        metadata.actual_seq_lengths_q_pa = offsets
        metadata.actual_seq_lengths_q_pa_cpu = offsets_cpu
        metadata.ori_sparse_indices = None
        metadata.ori_topk_length = None
        metadata.ori_mask_mode = 4
        metadata.ori_win_left = window - 1
        metadata.ori_win_right = 0
        metadata.kernel_metadata = dict(full.kernel_metadata)
        metadata.kernel_metadata["c1a_metadata"] = bindings.sparse_metadata(
            self._dsv4_q_head_num, 1, self._dsv4_head_dim,
            cu_seqlens_q=offsets, seqused_ori_kv=rebased.sequence_lengths, batch_size=len(seq_lens),
            max_seqlen_q=max(plan.query_lengths), max_seqlen_ori_kv=rebased.max_sequence_length,
            max_seqlen_cmp_kv=0, cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0,
            ori_win_left=window - 1, ori_win_right=0,
            layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=False,
        )
        full_buffer = self._v41_eager_buffer
        self._v41_eager_buffer = self._a3_tail_eager_buffer
        self.forward_metadata = metadata
        self._a3_tail_building = True
        try:
            self._v41_attach_metadata(batch)
            self._a3_tail_eager_buffer = self._v41_eager_buffer
        finally:
            self._v41_eager_buffer = full_buffer
            self.forward_metadata = full
            self._a3_tail_building = False
        self.tail_forward_metadata = metadata
        self._a3_tail_batch = batch
        if not self._a3_tail_logged and positions.shape[0] < sum(forward_batch.extend_seq_lens_cpu):
            logger.info("A3 bounded replay Prefill full_rows=%s tail_rows=%s reuses_swa_pages=%s",
                        sum(forward_batch.extend_seq_lens_cpu), positions.shape[0], rebased.page_indices is None)
            self._a3_tail_logged = True

    def write_tail_source_kv(self, *, layer, x, positions, forward_batch):
        if self._a3_tail_active:
            raise RuntimeError("Tail source must publish full-span compressed KV before entering the tail")
        if x.shape[0]:
            self.forward_low_ratio_sources(layer=layer, x=x, q_lora=None, positions=positions,
                                           forward_batch=forward_batch, run_indexer=False)
        self.tail_source_kv_layer_id = layer.layer_id

    def enter_late_layer_tail(self, forward_batch):
        if self._a3_tail_active or self.tail_forward_metadata is None:
            raise RuntimeError("No eager A3 tail state is available for this batch")
        full = self.forward_metadata
        self.forward_metadata = self.tail_forward_metadata
        self._a3_tail_active = True
        return full

    def exit_late_layer_tail(self, saved, forward_batch):
        self.forward_metadata = saved
        self.tail_source_kv_layer_id = None
        self._a3_tail_active = False

    def get_swa_out_cache_loc(self, forward_batch):
        if self._a3_tail_active:
            return self.forward_metadata.late_layer_tail.swa_out_cache_loc
        return super().get_swa_out_cache_loc(forward_batch)

    def _a3_tail_swa(self, bindings, q, k, layer, forward_batch, sink, save_kv_cache):
        if save_kv_cache:
            self.store_cache(layer_id=layer.layer_id, swa_k=k, forward_batch=forward_batch)
        fm = self.forward_metadata
        replay = fm.a3_swa_rebase
        out, _ = bindings.sparse(
            q, ori_kv=replay.cache(self.token_to_kv_pool.get_swa_buffer(layer.layer_id)),
            ori_block_table=replay.block_table, cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            seqused_ori_kv=replay.sequence_lengths, sinks=sink, metadata=fm.kernel_metadata["c1a_metadata"],
            softmax_scale=layer.scaling, cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0,
            ori_win_left=fm.ori_win_left, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
            topk_value_mode=1, return_softmax_lse=False,
        )
        return out
