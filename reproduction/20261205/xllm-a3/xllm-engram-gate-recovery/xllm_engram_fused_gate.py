"""One-pass FP32 Engram gate reductions for the xLLM A3 inference path."""

import torch
import triton
import triton.language as tl


@triton.jit
def gate_kernel(HIDDEN, ORIGINAL, KV, Q, K, MASK, OUTPUT,
                WIDTH: tl.constexpr, STREAMS: tl.constexpr, EPS: tl.constexpr,
                CLAMP: tl.constexpr, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    stream = row % STREAMS
    token = row // STREAMS
    column = tl.arange(0, BLOCK)
    valid = column < WIDTH
    offset = row * WIDTH + column
    x = tl.load(ORIGINAL + offset, valid, other=0).to(tl.float32)
    key = tl.load(KV + (token * (STREAMS + 1) + stream) * WIDTH + column, valid, other=0).to(tl.float32)
    qw = tl.load(Q + stream * WIDTH + column, valid, other=0).to(tl.float32)
    kw = tl.load(K + stream * WIDTH + column, valid, other=0).to(tl.float32)
    x_rstd = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    key_rstd = tl.rsqrt(tl.sum(key * key, axis=0) / WIDTH + EPS)
    dot = tl.sum(x * qw * kw * key, axis=0)
    dot = dot * x_rstd * key_rstd * (WIDTH ** -0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP))
    gate = tl.sigmoid(tl.where(dot < 0, -magnitude, magnitude))
    if HAS_MASK:
        gate = tl.where(tl.load(MASK + token) != 0, gate, 0.0)
    residual = tl.load(HIDDEN + offset, valid, other=0).to(tl.float32)
    value = tl.load(KV + (token * (STREAMS + 1) + STREAMS) * WIDTH + column, valid, other=0).to(tl.float32)
    tl.store(OUTPUT + offset, residual + gate * value, valid)


def fused_engram_gate_slice(output, hidden, kv, q_weight, k_weight, mask, eps, rotation, clamp=1e-6):
    count, streams, width = hidden.shape
    assert hidden.is_contiguous() and kv.is_contiguous() and output.is_contiguous()
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert mask is None or (mask.is_contiguous() and mask.numel() == count)
    if not count:
        return
    original = hidden
    if rotation is not None:
        original = (hidden.float().reshape(-1, rotation.size(0)) @ rotation).reshape_as(hidden)
    gate_kernel[(count * streams,)](
        hidden, original, kv, q_weight, k_weight, hidden if mask is None else mask, output,
        width, streams, eps, clamp, mask is not None, triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
