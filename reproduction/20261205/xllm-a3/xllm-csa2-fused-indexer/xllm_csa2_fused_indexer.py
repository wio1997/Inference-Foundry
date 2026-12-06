"""A3 BF16 QK followed by weighted FP32 head reduction for CSA2 prefill."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=8)
def cube_cores(device):
    return triton.runtime.driver.active.utils.get_device_properties(device)["num_aicore"]


@triton.jit(do_not_specialize=["QUERY_ROWS", "KEY_ROWS"])
def score_kernel(Q, K, W, OUT, QUERY_ROWS, KEY_ROWS, Q0: tl.constexpr, Q1: tl.constexpr,
                 K0: tl.constexpr, W0: tl.constexpr, QUERY_TILE: tl.constexpr, KEY_TILE: tl.constexpr):
    key_blocks = tl.cdiv(KEY_ROWS, KEY_TILE)
    query_blocks = tl.cdiv(QUERY_ROWS, QUERY_TILE)
    heads = tl.arange(0, 32)
    features = tl.arange(0, 128)
    for task in range(tl.program_id(0), query_blocks * key_blocks, tl.num_programs(0)):
        query_block = task // key_blocks
        key = task % key_blocks * KEY_TILE + tl.arange(0, KEY_TILE)
        keys = tl.load(K + key[:, None] * K0 + features[None, :],
                       key[:, None] < KEY_ROWS, other=0)
        for query_offset in tl.static_range(QUERY_TILE):
            row = query_block * QUERY_TILE + query_offset
            query = tl.load(Q + row * Q0 + heads[:, None] * Q1 + features[None, :],
                            row < QUERY_ROWS, other=0)
            dot = tl.dot(query, tl.trans(keys), allow_tf32=False)
            weights = tl.load(W + row * W0 + heads, row < QUERY_ROWS, other=0).to(tl.float32)
            scores = tl.sum(tl.maximum(dot, 0.0) * weights[:, None], axis=0)
            tl.store(OUT + row * KEY_ROWS + key, scores, (row < QUERY_ROWS) & (key < KEY_ROWS))


def fused_indexer_score(query, keys, weights, *, query_tile=2, key_tile=128):
    query_rows, heads, width = query.shape
    key_rows = keys.size(0)
    assert (heads, width) == (32, 128) and keys.shape == (key_rows, width)
    assert weights.shape == (query_rows, heads)
    assert query.dtype == keys.dtype == torch.bfloat16
    assert query.stride(-1) == keys.stride(-1) == weights.stride(-1) == 1
    output = torch.empty((query_rows, key_rows), dtype=torch.float32, device=query.device)
    if query_rows and key_rows:
        programs = triton.cdiv(query_rows, query_tile) * triton.cdiv(key_rows, key_tile)
        device = query.device.index
        if device is None:
            device = torch.npu.current_device()
        score_kernel[(min(cube_cores(device), programs),)](
            query, keys, weights, output, query_rows, key_rows, query.stride(0), query.stride(1),
            keys.stride(0), weights.stride(0), query_tile, key_tile,
        )
    return output


def fused_indexer_prefix_limits(visible, rows_per_call):
    padded = torch.nn.functional.pad(visible, (0, -visible.numel() % rows_per_call))
    return padded.view(-1, rows_per_call).amax(dim=1).tolist()


def fused_indexer_score_prefix(query, keys, weights, visible_keys, *, query_tile=2):
    capacity = keys.size(0)
    prefix = min(capacity, triton.cdiv(visible_keys, 128) * 128)
    score = fused_indexer_score(query, keys[:prefix], weights, query_tile=query_tile)
    if prefix != capacity:
        score = torch.nn.functional.pad(score, (0, capacity - prefix), value=float("-inf"))
    return score
