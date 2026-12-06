"""Restore native QLI compact page positions before the existing causal sort."""

import torch
import triton
import triton.language as tl


@triton.jit
def _restore_indices(
    indices, logical_pages, output,
    entries: tl.constexpr, topk: tl.constexpr, page_capacity: tl.constexpr, tile: tl.constexpr,
):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    selected = tl.load(indices + offset, offset < entries, other=-1)
    compact_page = selected // 16
    valid = (selected >= 0) & (compact_page < page_capacity)
    group = offset // (4 * topk)
    safe_index = tl.where(valid & (offset < entries), group * page_capacity + compact_page, 0)
    page = tl.load(logical_pages + safe_index)
    physical = page * 16 + selected % 16
    tl.store(output + offset, tl.where(valid, physical, -1), offset < entries)


def restore_virtual_indices(indices: torch.Tensor, logical_pages: torch.Tensor) -> torch.Tensor:
    """Translate 4-query group positions to original logical token positions."""
    rows, key_heads, topk = indices.shape
    groups, capacity = logical_pages.shape
    if (
        rows != 4 * groups or key_heads != 1 or not capacity or not topk
        or indices.dtype != torch.int32 or logical_pages.dtype != torch.int32
        or not indices.is_contiguous() or not logical_pages.is_contiguous()
        or indices.device != logical_pages.device
    ):
        raise ValueError("Unexpected compact QLI index or page table layout")
    result = torch.empty_like(indices)
    tile = 2048
    entries = indices.numel()
    _restore_indices[(triton.cdiv(entries, tile),)](
        indices, logical_pages, result, entries, topk, capacity, tile
    )
    return result
