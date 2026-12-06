"""Device bitmap packing for four-query A3 QLI groups."""

import torch
import triton
import triton.language as tl


@triton.jit
def _write_row_bits(
    candidates, visible, bitmap,
    width: tl.constexpr, block_count: tl.constexpr,
    key_block: tl.constexpr, tile: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, tile)
    block_ids = tl.load(candidates + row * width + columns, columns < width, other=-1)
    end = tl.load(visible + row)
    valid = (block_ids >= 0) & (block_ids < block_count) & (block_ids * key_block < end)
    safe = tl.where(valid, block_ids, block_count)
    tl.store(bitmap + row * (block_count + 1) + safe, valid.to(tl.int8))


@triton.jit
def _membership(bitmap, group, positions, block_count: tl.constexpr):
    row0 = bitmap + group * 4 * (block_count + 1)
    keep = positions < block_count
    safe = tl.where(keep, positions, block_count)
    first = tl.load(row0 + safe, keep, other=0).to(tl.int32)
    second = tl.load(row0 + block_count + 1 + safe, keep, other=0).to(tl.int32)
    third = tl.load(row0 + 2 * (block_count + 1) + safe, keep, other=0).to(tl.int32)
    fourth = tl.load(row0 + 3 * (block_count + 1) + safe, keep, other=0).to(tl.int32)
    return first + 2 * second + 4 * third + 8 * fourth


@triton.jit
def _count_bitmap_tiles(bitmap, counts, block_count: tl.constexpr, tiles: tl.constexpr, tile: tl.constexpr):
    pid = tl.program_id(0)
    group, idx = pid // tiles, pid % tiles
    positions = idx * tile + tl.arange(0, tile)
    membership = _membership(bitmap, group, positions, block_count)
    count = tl.sum((membership != 0).to(tl.int32), axis=0)
    tl.store(counts + pid, count)


@triton.jit
def _pack_bitmap_tiles(
    bitmap, offsets, packed, row_bits,
    block_count: tl.constexpr, tiles: tl.constexpr, tile: tl.constexpr, width: tl.constexpr,
):
    pid = tl.program_id(0)
    group, idx = pid // tiles, pid % tiles
    positions = idx * tile + tl.arange(0, tile)
    membership = _membership(bitmap, group, positions, block_count)
    keep = membership != 0
    first = tl.load(offsets + pid)
    compact = first + tl.cumsum(keep.to(tl.int32), axis=0) - 1
    safe = tl.where(keep, compact, width)
    tl.store(packed + group * (width + 1) + safe, tl.where(keep, positions, -1))
    tl.store(row_bits + group * (width + 1) + safe, tl.where(keep, membership, 0))


def compact_candidate_blocks_bitmap(candidate_blocks, visible_keys, key_count, block_size=8, *, tile=512):
    """Return the same block IDs and membership as the sort-based reference."""
    rows, candidates_per_row = candidate_blocks.shape
    if rows % 4 or visible_keys.shape != (rows,):
        raise ValueError("Expected four-query groups and one visibility bound per row")
    if not candidate_blocks.is_contiguous() or not visible_keys.is_contiguous():
        raise ValueError("Expected contiguous QLI candidates and visibility")
    if rows <= 0 or candidates_per_row <= 0 or key_count <= 0 or block_size <= 0:
        raise ValueError("Expected nonempty geometry")
    groups = rows // 4
    width = candidates_per_row * 4
    blocks = triton.cdiv(key_count, block_size)
    if tile <= 0 or tile & (tile - 1):
        raise ValueError("Expected a power-of-two tile size")
    tiles = triton.cdiv(blocks, tile)
    device = candidate_blocks.device
    bitmap = torch.zeros((rows, blocks + 1), dtype=torch.int8, device=device)
    counts = torch.empty((groups, tiles), dtype=torch.int32, device=device)
    packed = torch.full((groups, width + 1), -1, dtype=torch.int32, device=device)
    memberships = torch.zeros((groups, width + 1), dtype=torch.int32, device=device)
    _write_row_bits[(rows,)](candidate_blocks, visible_keys, bitmap,
                           candidates_per_row, blocks, block_size, triton.next_power_of_2(candidates_per_row))
    _count_bitmap_tiles[(groups * tiles,)](bitmap, counts, blocks, tiles, tile)
    inclusive = counts.cumsum(dim=-1, dtype=torch.int32)
    offsets = inclusive - counts
    _pack_bitmap_tiles[(groups * tiles,)](bitmap, offsets, packed, memberships, blocks, tiles, tile, width)
    return packed[:, :width], memberships[:, :width], inclusive[:, -1]
