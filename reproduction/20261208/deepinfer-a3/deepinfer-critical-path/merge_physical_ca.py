"""Apply FP32 SWA/CA weights without materializing full FP32 value tensors."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS"])
def _merge_values(SWA, CA, SWA_WEIGHT, CA_WEIGHT, OUT, ROWS,
                  HEADS: tl.constexpr, DIM: tl.constexpr,
                  SWA0: tl.constexpr, SWA1: tl.constexpr,
                  CA0: tl.constexpr, CA1: tl.constexpr,
                  GROUP_ROWS: tl.constexpr):
    column = tl.arange(0, DIM)
    for tile in range(tl.program_id(0), tl.cdiv(ROWS, GROUP_ROWS), tl.num_programs(0)):
        row_head = tile * GROUP_ROWS + tl.arange(0, GROUP_ROWS)
        row = row_head // HEADS
        head = row_head % HEADS
        valid = row_head < ROWS
        swa_weight = tl.load(SWA_WEIGHT + row_head, valid, other=0)
        ca_weight = tl.load(CA_WEIGHT + row_head, valid, other=0)
        swa_offset = row * SWA0 + head * SWA1
        ca_offset = row * CA0 + head * CA1
        swa_value = tl.load(SWA + swa_offset[:, None] + column[None, :], valid[:, None], other=0).to(tl.float32)
        ca_value = tl.load(CA + ca_offset[:, None] + column[None, :], valid[:, None], other=0).to(tl.float32)
        swa = tl.where(swa_weight[:, None] > 0, swa_value * swa_weight[:, None], 0.0)
        ca = tl.where(ca_weight[:, None] > 0, ca_value * ca_weight[:, None], 0.0)
        tl.store(OUT + row_head[:, None] * DIM + column[None, :], swa + ca, valid[:, None])


def merge_attention_values(swa, ca, swa_weight, ca_weight):
    rows, heads, dimension = swa.shape
    if ca.shape != swa.shape or swa.stride(-1) != 1 or ca.stride(-1) != 1:
        raise ValueError("SWA and CA values must have equal shape and a contiguous head dimension")
    if dimension != 512:
        raise ValueError("This A3 probe specializes the 512-element value dimension")
    out = torch.empty(swa.shape, device=swa.device, dtype=swa.dtype)
    total = rows * heads
    if total:
        grid = (min(48, triton.cdiv(total, 8)),)
        _merge_values[grid](
            swa, ca, swa_weight.contiguous(), ca_weight.contiguous(), out, total, heads, dimension,
            swa.stride(0), swa.stride(1), ca.stride(0), ca.stride(1), 8, enable_fp_fusion=False,
        )
    return out
