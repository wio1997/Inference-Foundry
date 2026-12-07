#!/usr/bin/env python3
"""Verify the query-tiled CSA2 visibility buffers against the original tensor path."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("original_csa2_attention", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_attention(module, length, ratio):
    from xllm.python.attention.backend import LayerCache

    generator = torch.Generator().manual_seed(1870 + length + ratio)
    prior = 2
    kv_length = prior + length
    hidden = 4
    window = 8
    backend = module.Csa2AttentionBackend(
        compress_ratios=[ratio], sliding_window=window, n_layers=1,
        num_heads=2, index_topk=8, index_n_heads=2, index_head_dim=hidden,
        rope_head_dim=hidden, device=torch.device("cpu"), dtype=torch.float32,
        kv_source_layer_ids=[0] if ratio else [], index_source_layer_ids=[],
        candidate_source_layer_id=-1, candidate_topk_blocks=8, candidate_block_size=2,
    )
    swa = torch.randn(82, window, hidden, generator=generator)
    block_table = torch.arange(1, 82, dtype=torch.int32).unsqueeze(0)
    group_tables = [block_table]
    shared = module.CSA2SharedRuntime()
    topk = None
    if ratio:
        key = torch.randn(6, 128, hidden, generator=generator)
        compressed_table = torch.arange(1, 6, dtype=torch.int32).unsqueeze(0)
        shared.key_cache = key
        shared.key_block_table = compressed_table
        group_tables.append(compressed_table)
        topk = torch.full((1, length, 3), -1, dtype=torch.int64)
        topk[..., 0] = window + length
        topk[..., 1] = window + length + torch.arange(length).div(ratio, rounding_mode="floor")
    backend.bind_kv_caches([LayerCache(key=None, value=None, swa=swa)])
    positions = torch.arange(prior, kv_length)
    metadata = backend._builder.build(
        group_tables, [kv_length], [length], positions,
        is_prefill=False, is_chunked_prefill=length > 1,
    )
    q = torch.randn(length, 2, hidden, generator=generator)
    kv = torch.randn(length, hidden, generator=generator)
    layer = SimpleNamespace(layer_id=0, mode=SimpleNamespace(compress_ratio=ratio))
    rows = []
    pick = module._picked_row_mask

    def record_tile(indices, columns):
        rows.append(indices.size(0))
        return pick(indices, columns)

    with patch.object(module, "_picked_row_mask", side_effect=record_tile):
        output = backend._csa2_attention(
            q, kv, layer, metadata, [length], metadata.seq_lens, topk, shared
        )
    return output, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    import xllm.python as runtime

    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python.attention import csa2_attention as candidate

    baseline = load_baseline(args.baseline)
    comparisons = []
    for length in (1, 256, 257, 513):
        for ratio in (0, 1, 2):
            expected, original_tiles = run_attention(baseline, length, ratio)
            actual, tiled = run_attention(candidate, length, ratio)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert original_tiles == [length]
            assert sum(tiled) == length and max(tiled) <= 256
            comparisons.append({"query_rows": length, "ratio": ratio, "visibility_tiles": tiled})
    print(json.dumps({"comparisons": comparisons, "bitwise_equal": True, "npu_execution": False}, indent=2))


if __name__ == "__main__":
    main()
