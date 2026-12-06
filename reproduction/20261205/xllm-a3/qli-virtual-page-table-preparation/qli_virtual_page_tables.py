"""Write the compact SGLang QLI page tables from an existing causal bitmap prefix sum."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["pages", "capacity", "bitmap_stride", "tiles_per_group"])
def _write_tables(bitmap, ranks, page_table, logical, physical,
                  pages, capacity, bitmap_stride, tiles_per_group, tile: tl.constexpr):
    work = tl.program_id(0)
    group = work // tiles_per_group
    slot = (work % tiles_per_group) * tile + tl.arange(0, tile)
    present = tl.load(bitmap + group * bitmap_stride + slot, slot < pages, other=0) != 0
    rank = tl.load(ranks + group * pages + slot, present, other=1) - 1
    original = tl.load(page_table + slot // 8, present, other=0) * 8 + slot % 8
    tl.store(logical + group * capacity + rank, slot, present)
    tl.store(physical + group * capacity + rank, original, present)

    used = tl.load(ranks + group * pages + pages - 1)
    pad = (slot >= used) & (slot < capacity)
    original_first_page = tl.load(page_table) * 8
    tl.store(logical + group * capacity + slot, 0, pad)
    tl.store(physical + group * capacity + slot, original_first_page, pad)


@triton.jit(do_not_specialize=["rows", "pages", "end"])
def _write_virtual_candidates(candidate, ranks, output, rows, pages, end,
                              width: tl.constexpr, tile: tl.constexpr):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = offset // width
    source = tl.load(candidate + offset, row < rows, other=-1)
    # Comparing block ID against ceil(query_end / 8) also avoids multiplying
    # an invalid int32 candidate by eight before masking.
    query_end = end - rows + row + 1
    valid = (row < rows) & (source >= 0) & (source < (query_end + 7) // 8)
    group = row // 4
    virtual_page = tl.load(ranks + group * pages + source // 2, valid, other=1) - 1
    mapped = virtual_page * 2 + source % 2
    tl.store(output + offset, tl.where(valid, mapped, -1), row < rows)


def write_page_tables(candidate, block_table, end, bitmap, ranks, capacity):
    """Produce the same logical, physical and remapped candidate tensors as stock."""
    rows, _, width = candidate.shape
    groups, pages = ranks.shape
    logical = torch.empty((groups, capacity), dtype=torch.int32, device=ranks.device)
    physical = torch.empty_like(logical)
    mapped = torch.empty_like(candidate)
    tile = 2048
    tiles_per_group = triton.cdiv(pages, tile)
    _write_tables[(groups * tiles_per_group,)](
        bitmap, ranks, block_table, logical, physical, pages, capacity,
        bitmap.stride(0), tiles_per_group, tile,
    )
    _write_virtual_candidates[(triton.cdiv(rows * width, tile),)](
        candidate, ranks, mapped, rows, pages, end, width, tile,
    )
    return logical, physical, mapped
