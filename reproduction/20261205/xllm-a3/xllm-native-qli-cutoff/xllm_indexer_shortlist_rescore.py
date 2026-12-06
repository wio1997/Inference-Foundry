"""A3 shortlist rescoring without materializing a per-query key tensor."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=8)
def cores(device):
    return triton.runtime.driver.active.utils.get_device_properties(device)["num_aicore"]


@triton.jit(do_not_specialize=["ROWS", "KEYS"])
def score_shortlist(Q, K, W, IDS, OUT, ROWS, KEYS, PICKS: tl.constexpr, TILE: tl.constexpr, REDUCE: tl.constexpr):
    blocks = tl.cdiv(PICKS, TILE)
    heads = tl.arange(0, 32)
    features = tl.arange(0, 128)
    columns = tl.arange(0, TILE)
    for item in range(tl.program_id(0), ROWS * blocks, tl.num_programs(0)):
        row = item // blocks
        slot = (item % blocks) * TILE + columns
        index = tl.load(IDS + row * PICKS + slot, slot < PICKS, other=-1)
        valid = (slot < PICKS) & (index >= 0) & (index < KEYS)
        safe = tl.where(valid, index, 0)
        # Discrete gather lowering must always receive an in-range address.
        keys = tl.load(K + safe[:, None] * 128 + features[None, :])
        query = tl.load(Q + row * 32 * 128 + heads[:, None] * 128 + features[None, :])
        dot = tl.dot(query, tl.trans(keys), allow_tf32=False)
        if REDUCE:
            weights = tl.load(W + row * 32 + heads).to(tl.float32)
            value = tl.sum(tl.maximum(dot, 0.0) * weights[:, None], axis=0)
            tl.store(OUT + row * PICKS + slot, tl.where(valid, value, -float("inf")), slot < PICKS)
        else:
            target = OUT + ((row * 32 + heads[:, None]) * PICKS + slot[None, :])
            tl.store(target, dot, slot[None, :] < PICKS)


def rescore(query, keys, weights, candidates, *, split=False):
    rows, heads, width = query.shape
    assert (heads, width) == (32, 128)
    assert query.is_contiguous() and keys.is_contiguous() and weights.is_contiguous()
    assert candidates.is_contiguous() and candidates.size(0) == rows
    assert query.dtype == keys.dtype == torch.bfloat16
    shape = (rows, heads, candidates.size(1)) if split else candidates.shape
    result = torch.empty(shape, dtype=torch.float32, device=query.device)
    if rows:
        tile = 128
        total = rows * triton.cdiv(candidates.size(1), tile)
        score_shortlist[(min(cores(query.device.index), total),)](
            query, keys, weights, candidates, result, rows, keys.size(0), candidates.size(1), tile, not split,
        )
    if split:
        result.relu_().mul_(weights.float().unsqueeze(-1))
        return result.sum(dim=1).masked_fill_(candidates < 0, float("-inf"))
    return result
