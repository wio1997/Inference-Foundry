"""Score gathered C2 BF16 shortlist keys without indirect loads in the dot kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rescore_c2_gathered(
    query, weights, keys, logits,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    position = tl.program_id(1) * TILE + tl.arange(0, TILE)
    heads = tl.arange(0, HEADS)
    coordinates = 2 * tl.arange(0, 64)
    k_ptr = keys + (row * WIDTH + position[:, None]) * 128 + coordinates[None, :]
    k_even = tl.load(k_ptr, mask=position[:, None] < WIDTH, other=0)
    k_odd = tl.load(k_ptr + 1, mask=position[:, None] < WIDTH, other=0)
    q_ptr = query + (row * HEADS + heads[:, None]) * 128 + coordinates[None, :]
    q_even = tl.load(q_ptr)
    q_odd = tl.load(q_ptr + 1)

    acc = tl.dot(q_even, tl.trans(k_even))
    acc += tl.dot(q_odd, tl.trans(k_odd))
    score = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
    weight = tl.load(weights + row * HEADS + heads).to(tl.float32)
    score = (score * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    score = tl.sum(score, axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(logits + row * WIDTH + position, score, mask=position < WIDTH)


def rescore_c2_gathered(query, weights, slots, expanded):
    """Score C2 compact rows whose padded entries already map to slot zero."""
    assert query.ndim == 3 and query.dtype == torch.bfloat16 and query.shape[-1] == 128
    assert expanded.ndim == 4 and expanded.shape[1:] == (64, 1, 128)
    assert expanded.dtype == torch.bfloat16 and expanded.is_contiguous()
    assert slots.ndim == 2 and slots.dtype == torch.int64
    assert slots.shape[0] == query.shape[0] and weights.shape == query.shape[:-1]
    assert query.device == weights.device == slots.device == expanded.device
    rows, heads, _ = query.shape
    width = slots.shape[1]
    output = torch.empty((rows, width), dtype=torch.float32, device=query.device)
    if not rows or not width:
        return output

    keys = expanded.view(-1, 128).index_select(0, slots.reshape(-1))
    query = query.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    tile = 64
    _rescore_c2_gathered[(rows, triton.cdiv(width, tile))](
        query, weights, keys, output, HEADS=heads, WIDTH=width, TILE=tile, num_warps=4,
    )
    return output
