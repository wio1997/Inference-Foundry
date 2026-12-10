"""Prepare the bounded dense KV pages directly from selected physical keys."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_pages_direct(indices, lengths, key, pages, native_lengths, has_keys, key_rows,
                       selected_stride, length_stride, page: tl.constexpr, pages_per_row: tl.constexpr,
                       width: tl.constexpr, step: tl.constexpr, with_lengths: tl.constexpr):
    page_id = tl.program_id(0)
    tile = tl.program_id(1)
    row = page_id // pages_per_row
    first = page_id % pages_per_row * page
    ordered = tl.arange(0, page)
    all_indices = tl.load(indices + row * selected_stride + first + ordered)
    valid = (all_indices >= 0) & (all_indices < key_rows)
    if with_lengths:
        limit = tl.load(lengths + row * length_stride)
        valid = valid & (first + ordered < limit)
    count = tl.sum(valid.to(tl.int32), axis=0)
    left = tile * step
    offset = left + tl.arange(0, step)
    selected = tl.load(indices + row * selected_stride + first + offset)
    real = (selected >= 0) & (selected < key_rows)
    if with_lengths:
        real = real & (first + offset < limit)
    previous = tl.sum((valid & (ordered < left)).to(tl.int32), axis=0)
    prefix = previous + tl.cumsum(real.to(tl.int32), axis=0)
    position = tl.where(real, prefix - 1, count + offset - prefix)
    source = tl.where(real, selected, 0).to(tl.int64)
    dims = tl.arange(0, width)
    values = tl.load(key + source[:, None] * width + dims[None, :])
    destination = (page_id * page + position).to(tl.int64)
    tl.store(pages + destination[:, None] * width + dims[None, :], values)
    if tile == 0:
        tl.store(native_lengths + page_id, tl.maximum(count, 1))
        tl.store(has_keys + page_id, count > 0)


def pack_pages_direct(indices, lengths, key, page=128):
    rows, slots = indices.shape
    if indices.stride(-1) != 1 or not key.is_contiguous():
        raise ValueError("Direct pages require contiguous selected rows and KV storage")
    pages_per_row = slots // page
    width = key.shape[-1]
    step = 16
    page_count = rows * pages_per_row
    pages = torch.empty((page_count, page, 1, width), dtype=key.dtype, device=key.device)
    native_lengths = torch.empty(page_count, dtype=torch.int32, device=key.device)
    has_keys = torch.empty((rows, pages_per_row), dtype=torch.bool, device=key.device)
    _pack_pages_direct[(page_count, page // step)](
        indices, indices if lengths is None else lengths, key, pages, native_lengths, has_keys,
        key.shape[0], indices.stride(0), 0 if lengths is None else lengths.stride(0),
        page, pages_per_row, width, step, lengths is not None,
    )
    return pages, native_lengths, has_keys
