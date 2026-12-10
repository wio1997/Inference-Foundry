"""Invert a page presence prefix sum with contiguous output writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_tables(
    ranks, block_table, logical, physical,
    pages: tl.constexpr, capacity: tl.constexpr, tiles: tl.constexpr,
    levels: tl.constexpr, tile: tl.constexpr,
):
    program = tl.program_id(0)
    group = program // tiles
    ordinal = (program % tiles) * tile + tl.arange(0, tile)
    rank_row = ranks + group * pages
    total = tl.load(rank_row + pages - 1)
    valid = (ordinal < capacity) & (ordinal < total)

    # ranks[p] counts present pages up to and including p. The first
    # position whose count exceeds the ordinal is the required logical page.
    left = tl.full((tile,), -1, tl.int32)
    for iteration in range(levels):
        step = 1 << (levels - iteration - 1)
        pivot = left + step
        probe = valid & (pivot < pages)
        count = tl.load(rank_row + pivot, probe, other=0)
        left = tl.where(probe & (count <= ordinal), pivot, left)
    page = tl.where(valid, left + 1, 0)
    token_page = tl.load(block_table + page // 8, ordinal < capacity, other=0)
    dst = group * capacity + ordinal
    tl.store(logical + dst, page, ordinal < capacity)
    tl.store(physical + dst, token_page * 8 + page % 8, ordinal < capacity)


def gather_page_tables(ranks: torch.Tensor, block_table: torch.Tensor, capacity: int):
    """Return logical and physical tables for the existing C1 layout."""
    if ranks.ndim != 2 or block_table.ndim != 2 or block_table.shape[0] != 1:
        return None
    groups, pages = ranks.shape
    if (
        not groups or not 0 < capacity <= pages or block_table.numel() < (pages + 7) // 8
        or ranks.dtype != torch.int32 or block_table.dtype != torch.int32
        or not ranks.is_contiguous() or not block_table.is_contiguous()
        or ranks.device != block_table.device
    ):
        return None
    logical = torch.empty((groups, capacity), dtype=torch.int32, device=ranks.device)
    physical = torch.empty_like(logical)
    tile = 512
    tiles = triton.cdiv(capacity, tile)
    _gather_tables[(groups * tiles,)](
        ranks, block_table, logical, physical, pages, capacity, tiles, pages.bit_length(), tile,
    )
    return logical, physical
