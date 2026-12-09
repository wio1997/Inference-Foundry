"""Prepare each bounded DeepInfer KV page and its length in one NPU launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_pages(Selected, Lengths, Packed, NativeLengths, HasKeys,
                key_rows, row_stride, length_stride,
                PAGES_PER_ROW: tl.constexpr, PAGE: tl.constexpr, WITH_LENGTHS: tl.constexpr):
    page = tl.program_id(0)
    row = page // PAGES_PER_ROW
    block = page % PAGES_PER_ROW
    col = tl.arange(0, PAGE)
    original_position = block * PAGE + col
    selected = tl.load(Selected + row * row_stride + original_position)
    valid = (selected >= 0) & (selected < key_rows)
    if WITH_LENGTHS:
        valid = valid & (original_position < tl.load(Lengths + row * length_stride))
    slots = valid.to(tl.int32)
    prefix = tl.cumsum(slots, axis=0)
    count = tl.sum(slots, axis=0)
    # Valid positions occupy [0, count) in source order. All other positions
    # occupy the remaining suffix and point to the safe key at index zero.
    position = tl.where(valid, prefix - 1, count + col - prefix)
    tl.store(Packed + page * PAGE + position, tl.where(valid, selected, 0))
    tl.store(NativeLengths + page, tl.maximum(count, 1))
    tl.store(HasKeys + page, count > 0)


def pack_indices(selected, lengths, key_rows, page_size):
    rows, slots = selected.shape
    pages = slots // page_size
    packed = torch.empty((rows, pages, page_size), dtype=torch.int64, device=selected.device)
    native_lengths = torch.empty(rows * pages, dtype=torch.int32, device=selected.device)
    has_keys = torch.empty((rows, pages), dtype=torch.bool, device=selected.device)
    _pack_pages[(rows * pages,)](
        selected, lengths if lengths is not None else selected, packed, native_lengths, has_keys,
        key_rows, selected.stride(0), 0 if lengths is None else lengths.stride(0),
        pages, page_size, lengths is not None,
    )
    return packed, native_lengths, has_keys
