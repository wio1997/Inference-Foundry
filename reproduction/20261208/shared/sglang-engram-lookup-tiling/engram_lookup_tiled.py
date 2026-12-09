"""Group multiple exact INT8/E8M0 Engram lookups into one NPU program."""

import triton
import triton.language as tl

from engram_npu_uva_kernel import _decode_e8m0


@triton.jit
def gather_tiled(codes_ptrs, scales_ptrs, ids, output, total_rows, count,
                 width: tl.constexpr, group: tl.constexpr, chunk: tl.constexpr,
                 tile_rows: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    present = row < count
    index = tl.load(ids + row, present, other=-1).to(tl.int64)
    owned = present & (index >= 0) & (index < total_rows)
    safe = tl.where(owned, index, 0)
    block = safe // chunk
    local = safe % chunk
    codes = tl.load(codes_ptrs + block).to(tl.pointer_type(tl.int8))
    scales = tl.load(scales_ptrs + block).to(tl.pointer_type(tl.uint8))
    cols = tl.arange(0, width)
    groups = tl.arange(0, width // group)
    values = tl.load(codes[:, None] + local[:, None] * width + cols[None, :],
                     owned[:, None], other=0).to(tl.float32)
    exponent = tl.load(scales[:, None] + local[:, None] * (width // group) + groups[None, :],
                       owned[:, None], other=0)
    decoded = _decode_e8m0(exponent)
    weighted = tl.reshape(values, (tile_rows, width // group, group)) * decoded[:, :, None]
    result = tl.reshape(weighted, (tile_rows, width)).to(tl.bfloat16)
    tl.store(output + row[:, None] * width + cols[None, :],
             tl.where(owned[:, None], result, tl.zeros_like(result)), present[:, None])
