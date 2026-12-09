"""Group lookup rows while preserving the A3 scalar UVA pointer lowering."""

import triton
import triton.language as tl

from engram_npu_uva_kernel import _decode_e8m0


@triton.jit
def gather_rowloop(codes_ptrs, scales_ptrs, ids, output, total_rows, count,
                   width: tl.constexpr, group: tl.constexpr, chunk: tl.constexpr,
                   tile_rows: tl.constexpr):
    start = tl.program_id(0) * tile_rows
    col = tl.arange(0, width)
    groups = tl.arange(0, width // group)
    for offset in tl.static_range(tile_rows):
        row = start + offset
        in_range = row < count
        index = tl.load(ids + row, in_range, other=-1).to(tl.int64)
        valid = in_range & (index >= 0) & (index < total_rows)
        safe = tl.where(valid, index, 0)
        block = safe // chunk
        local = safe % chunk
        codes = tl.load(codes_ptrs + block).to(tl.pointer_type(tl.int8))
        scales = tl.load(scales_ptrs + block).to(tl.pointer_type(tl.uint8))
        values = tl.load(codes + local * width + col).to(tl.float32)
        exponent = tl.load(scales + local * (width // group) + groups)
        decoded = _decode_e8m0(exponent)
        weighted = tl.reshape(values, (width // group, group)) * decoded[:, None]
        result = tl.reshape(weighted, (width,)).to(tl.bfloat16)
        tl.store(output + row * width + col, tl.where(valid, result, tl.zeros_like(result)), in_range)
