#!/usr/bin/env python3
"""Time selected-key CSA2 against its current dense score path on one 910C die."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from types import ModuleType, SimpleNamespace

import torch

from probe_xllm_csa2_query_tile import load_baseline


def timed(function):
    torch.npu.synchronize()
    start = time.perf_counter()
    function()
    torch.npu.synchronize()
    return round((time.perf_counter() - start) * 1000, 3)


def make_call(module, device, prefix, rows, heads):
    from xllm.python.attention.backend import LayerCache

    page = window = 128
    dim = 512
    count = (prefix + rows) // 2
    key_pages = (count + page - 1) // page
    gen = torch.Generator().manual_seed(1819)

    def random_data(*size):
        return (torch.randn(size, generator=gen) * 0.25).to(device, torch.bfloat16)

    can = module.Csa2AttentionBackend(
        compress_ratios=[2], sliding_window=window, n_layers=1,
        num_heads=heads, index_topk=512, index_n_heads=32, index_head_dim=128,
        rope_head_dim=64, device=device, dtype=torch.bfloat16,
        kv_source_layer_ids=[0], index_source_layer_ids=[0],
        candidate_source_layer_id=0, candidate_topk_blocks=2048, candidate_block_size=8,
    )
    swa = random_data(3, page, 1, dim)
    key = random_data(key_pages, page, 1, dim)
    swa_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    key_table = torch.arange(key_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache = LayerCache(key=key, value=None, swa=swa)
    can.bind_kv_caches([cache])
    # Per-layer cache mapping is [compressed key, compressed index, SWA, KV state, score state].
    metadata = SimpleNamespace(block_tables=[[key_table, key_table, swa_table, swa_table, swa_table]],
                               is_acl_graph=False)
    shared = module.CSA2SharedRuntime()
    shared.key_cache = key
    shared.key_block_table = key_table
    layer = SimpleNamespace(layer_id=0, mode=SimpleNamespace(compress_ratio=2))
    keys = torch.randint(prefix // 2, (1, rows, 512), generator=gen, dtype=torch.int32)
    picks = (keys + window + rows).to(device)
    q = random_data(rows, heads, dim)
    kv = random_data(rows, dim)
    ctx = torch.tensor([prefix + rows], dtype=torch.int32, device=device)
    return lambda: can._csa2_attention(q, kv, layer, metadata, [rows], ctx, picks, shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    import torch_npu
    import xllm.python as runtime

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python.attention import csa2_attention as candidate

    original = load_baseline(args.original)
    measurements = []
    for prefix in (32768, 130560):
        baseline_call = make_call(original, device, prefix, 512, 16)
        candidate_call = make_call(candidate, device, prefix, 512, 16)
        old = baseline_call()
        new = candidate_call()
        torch.testing.assert_close(new, old, atol=0.002, rtol=0.015)
        before = [timed(baseline_call) for _ in range(2)]
        trial = [timed(candidate_call) for _ in range(4)]
        after = [timed(baseline_call) for _ in range(2)]
        measurements.append({
            "prefix": prefix, "query_rows": 512, "local_heads": 16,
            "compression_ratio": 2, "topk": 512,
            "baseline_ms": before + after, "selected_key_ms": trial,
            "baseline_median_ms": statistics.median(before + after),
            "candidate_median_ms": statistics.median(trial),
            "output_max_abs_error": (new.float() - old.float()).abs().max().item(),
        })
    print(json.dumps({
        "scope": "One 910C die, CANN 9.3 fixed image, synthetic BF16 sparse prefill; excludes actual model and service",
        "measurements": measurements,
        "end_to_end_measured": False,
    }, indent=2))


if __name__ == "__main__":
    main()
