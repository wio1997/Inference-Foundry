"""Sort two 256-position tiles and write the exact 512-position Prefill output."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sort_halves(Indices, Sorted, index_row_stride, index_column_stride, tile: tl.constexpr):
    row = tl.program_id(0)
    half = tl.program_id(1)
    lanes = tl.arange(0, tile)
    columns = half * tile + lanes
    # 32K positions and their sentinels fit exactly in FP32 gather lanes.
    values = tl.load(Indices + row * index_row_stride + columns * index_column_stride).to(tl.float32)
    for level in range(1, 9):
        for turn in range(level):
            distance = 1 << (level - 1 - turn)
            peer = tl.gather(values, lanes ^ distance, axis=0)
            take_lower = ((lanes & distance) == 0) == ((lanes & (1 << level)) == 0)
            values = tl.where(take_lower, tl.minimum(values, peer), tl.maximum(values, peer))
    tl.store(Sorted + row * (2 * tile) + columns, values.to(tl.int32))


@triton.jit
def _merge_value(Left, Right, rank, tile: tl.constexpr):
    # Find the partition of the first `rank` elements between the two sorted halves.
    low = tl.maximum(rank - tile, 0)
    high = tl.minimum(rank, tile)
    for _ in range(9):
        left_count = (low + high) // 2
        right_count = rank - left_count
        left_next = tl.load(Left + left_count, left_count < tile, other=2147483647)
        right_last = tl.load(Right + right_count - 1, right_count > 0, other=-2147483648)
        shift_right = left_next < right_last
        low = tl.where(shift_right, left_count + 1, low)
        high = tl.where(shift_right, high, left_count)
    right_count = rank - low
    left_last = tl.load(Left + low - 1, low > 0, other=-2147483648)
    right_last = tl.load(Right + right_count - 1, right_count > 0, other=-2147483648)
    return tl.maximum(left_last, right_last)


@triton.jit(do_not_specialize=['length'])
def _merge_write(
    Sorted, Tokens, Lengths, Slots, Pages, Raw, length,
    token_stride, length_stride, slot_stride,
    page_row_stride, page_column_stride, raw_row_stride, raw_column_stride,
    tile: tl.constexpr, WRITE_PAGES: tl.constexpr,
):
    row = tl.program_id(0)
    half = tl.program_id(1)
    column = half * tile + tl.arange(0, tile)
    left = Sorted + row * (2 * tile)
    ordered = _merge_value(left, left + tile, column + 1, tile)
    token = tl.load(Tokens + row * token_stride).to(tl.int32)
    visible = tl.load(Lengths + row * length_stride).to(tl.int32)
    valid = ordered < visible
    if WRITE_PAGES:
        index = tl.minimum(ordered, length - 1)
        index = tl.where(index < 0, index + length, index)
        physical = tl.load(Slots + index * slot_stride, valid, other=-1)
        tl.store(Pages + token * page_row_stride + column * page_column_stride,
                 tl.where(valid, physical, -1).to(tl.int32))
    tl.store(Raw + token * raw_row_stride + column * raw_column_stride,
             tl.where(valid, ordered, -1))


def write_prefill(inputs, request, chunk, indices):
    rows, width = indices.shape
    assert width == request.k == 512 and 0 < request.lc <= 32768
    if not rows:
        return
    raw = inputs.out_raw_indices
    pages = inputs.out_page_indices
    write_pages = pages is not None
    if pages is None:
        pages = raw
    scratch = torch.empty((rows, width), dtype=torch.int32, device=indices.device)
    grid = (rows, 2)
    _sort_halves[grid](indices, scratch, *indices.stride(), 256, num_warps=4)
    _merge_write[grid](
        scratch, chunk.tok, chunk.lens, request.slots, pages, raw, request.lc,
        chunk.tok.stride(0), chunk.lens.stride(0), request.slots.stride(0),
        *pages.stride(), *raw.stride(), 256, write_pages, num_warps=4,
    )
