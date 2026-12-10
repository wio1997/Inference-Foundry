"""Count finalized 512-column QLI indices from their valid-prefix boundary."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _prefix_lengths(indices, lengths, rows, block_rows: tl.constexpr):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    present = row < rows
    base = indices + row * 512
    last = tl.load(base + 511, present, other=-1)
    full = last >= 0
    first = tl.load(base, present & ~full, other=-1)
    partial = present & ~full & (first >= 0)

    count = tl.full((block_rows,), 0, tl.int32)
    for bit in range(9):
        increment = 1 << (8 - bit)
        probe = count + increment
        token = tl.load(base + probe - 1, partial, other=-1)
        count = tl.where(partial & (token >= 0), probe, count)
    tl.store(lengths + row, tl.where(full, 512, count), present)


def write_prefix_lengths(indices: torch.Tensor, lengths: torch.Tensor) -> bool:
    """Fill lengths for the pinned chronological finalizer's contiguous output."""
    if indices.ndim != 2:
        return False
    rows, width = indices.shape
    if (
        rows == 0 or width != 512 or lengths.shape != (rows, 1)
        or indices.dtype != torch.int32 or lengths.dtype != torch.int32
        or indices.device != lengths.device or not indices.is_contiguous() or not lengths.is_contiguous()
    ):
        return False
    _prefix_lengths[(triton.cdiv(rows, 128),)](indices, lengths, rows, 128)
    return True
