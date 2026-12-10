"""Check the existing QLI cutoff guard while restoring compact indices."""

import torch
import triton
import triton.language as tl


TOPK = 512
BAND_WIDTH = 576
ROWS_PER_GROUP = 4


@triton.jit
def _fused_cutoff_restore(
    banded, logical_pages, output, risky,
    capacity: tl.constexpr, topk: tl.constexpr, width: tl.constexpr,
):
    group = tl.program_id(0)
    local = tl.arange(0, 4 * topk)
    row = group * 4 + local // topk
    column = local % topk
    selected = tl.load(banded + row * width + column)
    compact_page = selected // 16
    valid = (selected >= 0) & (compact_page < capacity)
    address = tl.where(valid, group * capacity + compact_page, 0)
    page = tl.load(logical_pages + address)
    physical = page * 16 + selected % 16
    tl.store(output + group * 4 * topk + local, tl.where(valid, physical, -1))

    row_in_group = tl.arange(0, 4)
    score_row = group * 4 + row_in_group
    selected_bits = tl.load(banded + score_row * width + topk + 31)
    omitted_bits = tl.load(banded + score_row * width + topk + 32)
    selected_score = tl.cast(selected_bits, tl.float32, bitcast=True)
    omitted_score = tl.cast(omitted_bits, tl.float32, bitcast=True)
    nonfinite_selected = (selected_bits & 0x7F800000) == 0x7F800000
    nonfinite_omitted = (omitted_bits & 0x7F800000) == 0x7F800000
    magnitude = tl.maximum(tl.abs(selected_score), tl.abs(omitted_score))
    margin = magnitude * 4.76837158203125e-07
    cutoff_gap = selected_score - omitted_score
    unsafe = (nonfinite_selected | nonfinite_omitted |
              (omitted_score < -1.0e25) | (cutoff_gap <= margin))
    tl.store(risky + score_row, unsafe)


def fused_cutoff_restore(banded: torch.Tensor, logical_pages: torch.Tensor):
    """Return (risk mask, restored indices) for the supported native score band."""
    if banded.ndim != 3 or logical_pages.ndim != 2:
        return None
    rows, key_heads, width = banded.shape
    groups, capacity = logical_pages.shape
    if (
        key_heads != 1 or width != BAND_WIDTH or not groups or not capacity
        or rows != ROWS_PER_GROUP * groups or banded.dtype != torch.int32
        or logical_pages.dtype != torch.int32 or not banded.is_contiguous()
        or not logical_pages.is_contiguous() or banded.device != logical_pages.device
    ):
        return None
    result = torch.empty((rows, 1, TOPK), device=banded.device, dtype=torch.int32)
    risky = torch.empty((rows, 1), device=banded.device, dtype=torch.bool)
    _fused_cutoff_restore[(groups,)](banded, logical_pages, result, risky, capacity, TOPK, BAND_WIDTH)
    return risky, result
