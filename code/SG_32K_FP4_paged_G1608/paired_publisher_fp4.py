"""Reuse each FP4 tile across two adjacent verification rows of the same request."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    _fp4_index_k_tile,
    _fp4_index_logits_from_k,
    _fp4_index_row_query,
)


@triton.jit
def _single_request_scores(
    req_table, packed, scores, row, request, length, even, odd, weights,
    capacity, req_stride, packed_stride, score_stride, page_slots,
    BLOCK: tl.constexpr, HALF_D: tl.constexpr,
):
    for tile in range(tl.program_id(1), tl.cdiv(length, BLOCK), tl.num_programs(1)):
        columns = tile * BLOCK + tl.arange(0, BLOCK)
        valid = columns < length
        slots = tl.load(req_table + request * req_stride + columns, valid, other=0).to(tl.int64)
        low, high = _fp4_index_k_tile(packed, slots, valid, page_slots, packed_stride, BLOCK, HALF_D)
        logit = _fp4_index_logits_from_k(even, odd, weights, low, high, valid)
        tl.store(scores + row * score_stride + columns, logit, columns < capacity)


@triton.jit
def _paired_publisher_fp4(
    q, weights, request_rows, request_table, visible_lengths, packed, scores,
    capacity, page_slots, packed_stride, req_stride, score_stride,
    q_batch_stride, q_head_stride, weight_stride,
    HEADS: tl.constexpr, HALF_D: tl.constexpr, BLOCK: tl.constexpr,
):
    left = tl.program_id(0) * 2
    right = left + 1
    req_left = tl.load(request_rows + left).to(tl.int64)
    req_right = tl.load(request_rows + right).to(tl.int64)
    len_left = tl.minimum(tl.load(visible_lengths + left), capacity)
    len_right = tl.minimum(tl.load(visible_lengths + right), capacity)
    ql_even, ql_odd, wl = _fp4_index_row_query(q, weights, left, q_batch_stride,
                                             q_head_stride, weight_stride, HEADS, HALF_D)
    qr_even, qr_odd, wr = _fp4_index_row_query(q, weights, right, q_batch_stride,
                                             q_head_stride, weight_stride, HEADS, HALF_D)
    if (req_left == req_right) & ((len_left > 0) & (len_right > 0)):
        shared_len = tl.maximum(len_left, len_right)
        for tile in range(tl.program_id(1), tl.cdiv(shared_len, BLOCK), tl.num_programs(1)):
            columns = tile * BLOCK + tl.arange(0, BLOCK)
            slots = tl.load(request_table + req_left * req_stride + columns,
                            columns < shared_len, other=0).to(tl.int64)
            low, high = _fp4_index_k_tile(packed, slots, columns < shared_len, page_slots,
                                        packed_stride, BLOCK, HALF_D)
            left_scores = _fp4_index_logits_from_k(ql_even, ql_odd, wl, low, high, columns < len_left)
            right_scores = _fp4_index_logits_from_k(qr_even, qr_odd, wr, low, high, columns < len_right)
            tl.store(scores + left * score_stride + columns, left_scores, columns < capacity)
            tl.store(scores + right * score_stride + columns, right_scores, columns < capacity)
    else:
        _single_request_scores(request_table, packed, scores, left, req_left, len_left, ql_even, ql_odd,
                               wl, capacity, req_stride, packed_stride, score_stride, page_slots, BLOCK, HALF_D)
        _single_request_scores(request_table, packed, scores, right, req_right, len_right, qr_even, qr_odd,
                               wr, capacity, req_stride, packed_stride, score_stride, page_slots, BLOCK, HALF_D)


def score_paired_c1_publisher(q, weights, requests, request_table, lengths, packed,
                              page_slots, capacity, ratio):
    """Score the 96 physical query rows used by the C16 DSPARK verification graph."""
    assert q.shape == (96, 32, 128) and q.dtype == torch.bfloat16
    assert weights.shape == (96, 32) and requests.shape == lengths.shape == (96,)
    assert ratio == 1 and page_slots == 64 and request_table.stride(1) == 1
    assert 0 < capacity <= request_table.shape[1]
    assert packed.ndim == 2 and packed.shape[1] == 64 * 68 and packed.dtype == torch.uint8
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    requests = requests.contiguous()
    lengths = lengths.contiguous()
    scores = torch.full((96, capacity), -torch.inf, dtype=torch.float32, device=q.device)
    _paired_publisher_fp4[(48, 2)](
        q, weights, requests, request_table, lengths, packed, scores, capacity, page_slots,
        packed.stride(0), request_table.stride(0), scores.stride(0), q.stride(0), q.stride(1),
        weights.stride(0), HEADS=32, HALF_D=64, BLOCK=32, num_warps=4,
    )
    return scores
