#!/usr/bin/env python3
"""Compare dense and selected-key replay for four DSpark verify request slots."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from probe_xllm_csa2_paged_decode import load_attention


def make_inputs(active_requests, backend, capacity, ratio):
    generator = torch.Generator().manual_seed(30541989)
    device = "npu:0"
    width, heads, window, page_size = 512, 16, 128, 128
    rows = [5] * 4
    page_count = capacity // page_size
    prompt_length = capacity * ratio - 2048
    lengths = [prompt_length + 5 + 16 * slot if slot < active_requests else 0 for slot in range(len(rows))]

    def matrix(shape):
        return (torch.randn(shape, generator=generator) * 0.4).bfloat16().to(device)

    query = matrix((sum(rows), heads, width))
    new_kv = matrix((sum(rows), width))
    cache = matrix((page_count, page_size, 1, width))
    swa = matrix((len(rows), window, 1, width))
    tables = torch.stack([torch.randperm(page_count, generator=generator) for _ in rows])
    tables = tables.to(device=device, dtype=torch.int32)
    swa_table = torch.arange(len(rows), device=device, dtype=torch.int32)[:, None]
    context = torch.tensor(lengths, device=device, dtype=torch.int64)
    indices = torch.stack([
        torch.randint(0, max(1, (length - 5) // ratio), (5, 512), generator=generator) + window + 5
        if length else torch.full((5, 512), -1)
        for length in lengths
    ]).to(device)
    indices[:active_requests, :, :4] = torch.tensor([0, 2, -1, -1], device=device)
    sinks = (torch.randn(heads, generator=generator) * 0.3).to(device)
    layer = SimpleNamespace(
        mode=SimpleNamespace(compress_ratio=ratio), layer_id=0, attn_sink_loaded=True, attn_sink=sinks,
    )
    state = SimpleNamespace(
        sliding_window=window,
        _kv_caches=[SimpleNamespace(swa=swa)],
        _resolve_cache_mapping=lambda *args: SimpleNamespace(ori_cache_idx=0),
        _committed_capacity=lambda *args: capacity,
        _gather_cache_rows=backend["_gather_cache_rows"],
    )
    metadata = SimpleNamespace(block_tables=swa_table, is_acl_graph=True)
    shared = SimpleNamespace(key_cache=cache, key_block_table=tables)
    return (state, query, new_kv, layer, metadata, rows, context, indices, shared), tables


def prepare_graph(call):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        call()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = call()
    return graph, output


def timed_replay(graph):
    graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(6):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    return {"samples_ms": samples, "median_ms": median(samples)}


def difference(left, right, active_requests):
    maximum = float((left.float() - right.float()).abs().max().cpu())
    padded = active_requests * 5
    assert maximum <= 0.001953125 and bool(torch.isfinite(right).all().cpu())
    assert torch.equal(left[padded:], right[padded:])
    return maximum


def run_case(active_requests, dense, paged, capacity, ratio):
    args, page_tables = make_inputs(active_requests, dense, capacity, ratio)
    calls = 0
    paged_decode = paged["_csa2_paged_decode"]

    def checked_paged_decode(*args):
        nonlocal calls
        calls += 1
        return paged_decode(*args)

    paged["_csa2_paged_decode"] = checked_paged_decode
    try:
        dense_call = lambda: dense["_csa2_attention"](*args)
        paged_call = lambda: paged["_csa2_attention"](*args)
        delta = difference(dense_call(), paged_call(), active_requests)
        assert calls == 4
        dense_graph, dense_out = prepare_graph(dense_call)
        paged_graph, paged_out = prepare_graph(paged_call)
        timings = [timed_replay(graph) for graph in (dense_graph, paged_graph)]
        deltas = []
        for change in (False, True):
            if change:
                page_tables.copy_(page_tables.roll(3, dims=-1))
            dense_graph.replay()
            paged_graph.replay()
            torch.npu.synchronize()
            deltas.append(difference(dense_out, paged_out, active_requests))
    finally:
        paged["_csa2_paged_decode"] = paged_decode
    return {
        "shape": {"request_slots": 4, "active_requests": active_requests, "query_rows_per_request": 5,
                  "compressed_capacity": capacity, "compression_ratio": ratio},
        "eager_max_abs_bf16": delta,
        "replay_max_abs_bf16": deltas,
        "dense_graph_replay": timings[0],
        "paged_graph_replay": timings[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--bucket-grid", action="store_true",
                        help="Measure the service's uncovered 32K/64K/128K graph buckets")
    args = parser.parse_args()
    dense, paged = (load_attention(path, True) for path in (args.base, args.candidate))
    for environment in (dense, paged):
        environment["_ENABLE_LOCAL_SWA_PREFILL"] = True
        environment["_ENABLE_TRITON_SELECTED_PREFILL"] = True
    if not args.npu:
        print("Both production attention variants compiled as Python source.")
        return

    import torch_npu  # noqa: F401
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    shapes = ((1, 34816),)
    if args.bucket_grid:
        shapes += ((1, 67584), (2, 17408), (2, 33792), (2, 66560))
    for ratio, capacity in shapes:
        for active in (4, 1):
            print(json.dumps(run_case(active, dense, paged, capacity, ratio)), flush=True)


if __name__ == "__main__":
    main()
