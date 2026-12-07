"""Read the native C1 cutoff for one already-detected serving mismatch."""

import math
import struct


DIAGNOSTIC_WIDTH = 576
TOKEN_WIDTH = 512
PAGE_ROWS = 16


def measure_native_cutoff(partition, state, row, tensors, candidates, table, original, compact):
    import torch

    from qli_query_rows import build_local_qli_metadata, call_local_qli

    plan = partition.plan
    if plan.ratio != 1:
        raise ValueError("The native score-band fixture only covers C1")
    q, q_scale, weights, key, key_scale = tensors
    width = candidates.shape[-1]
    dense_metadata = build_local_qli_metadata(partition.bindings, plan, q.device, topk=DIAGNOSTIC_WIDTH)
    dense, _ = call_local_qli(
        partition.bindings, plan, q, q_scale, weights, key, key_scale, table,
        dense_metadata, mode=2, candidates=candidates, topk=DIAGNOSTIC_WIDTH,
        candidate_blocks=width, candidate_block_size=8, query_is_local=True,
    )
    groups = state.used_keys.numel()
    virtual_metadata = partition.bindings.qli_metadata(
        32, 1, 128, DIAGNOSTIC_WIDTH, 2, cu_seqlens_q=state.cu_query,
        seqused_k=state.used_keys, batch_size=groups, max_seqlen_q=4,
        max_seqlen_k=state.group_capacity * PAGE_ROWS, layout_q="TND",
        layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    virtual, _, _ = partition.bindings.qli(
        q.contiguous(), key.view(-1, PAGE_ROWS, 1, 128), weights.contiguous(),
        q_scale.contiguous(), key_scale.view(-1, PAGE_ROWS, 1), DIAGNOSTIC_WIDTH, 2,
        block_table=state.physical, metadata=virtual_metadata,
        candidate_mode=2, candidate_topk_blocks=width, candidate_block_size=8,
        candidate_topk_index=state.virtual_candidates, cu_seqlens_q=state.cu_query,
        seqused_k=state.used_keys, max_seqlen_q=4, layout_q="TND",
        layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    dense_row, virtual_row = dense[row, 0], virtual[row, 0]
    virtual_prefix = virtual_row[:TOKEN_WIDTH].clamp_min(0).long()
    physical_ordinals = virtual_prefix.div(PAGE_ROWS, rounding_mode="floor")
    logical = state.logical[row // 4, physical_ordinals] * PAGE_ROWS + virtual_prefix.remainder(PAGE_ROWS)
    logical = torch.where(virtual_row[:TOKEN_WIDTH] >= 0, logical, -1)
    if not torch.equal(dense_row[:TOKEN_WIDTH].sort().values, original):
        raise ValueError("Diagnostic width changes the original selection")
    if not torch.equal(logical.sort().values.to(compact.dtype), compact):
        raise ValueError("Diagnostic width changes the compact selection")

    def report(words):
        # Output words [512, 576) contain FP32 scores at ranks [480, 544).
        band = words[512:].contiguous().view(torch.float32).cpu().tolist()
        if len(band) != 64 or not all(math.isfinite(value) for value in band):
            raise ValueError("Invalid native cutoff band")
        if any(left < right for left, right in zip(band, band[1:])):
            raise ValueError("Native cutoff band is out of rank order")
        selected, first_omitted = band[31:33]
        return {
            "selected_score_bits": struct.pack(">f", selected).hex(),
            "first_omitted_score_bits": struct.pack(">f", first_omitted).hex(),
            "selected_minus_first_omitted": selected - first_omitted,
            "exact_cutoff_tie": selected == first_omitted,
        }

    return {"original": report(dense_row), "compact": report(virtual_row),
            "standard_512_selections_reproduced": True}
