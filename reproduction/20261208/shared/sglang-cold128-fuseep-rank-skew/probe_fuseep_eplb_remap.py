"""Check the actual EPLB lookup math and enqueue timing on one Ascend NPU."""

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic_ns
from types import SimpleNamespace
from typing import Optional

import torch
import torch_npu

from fuseep_eplb_remap import remap


PLACEMENT_SHA256 = "7411c5d7143c5103b8b4a6b53f43abb225701e9abc9b2c5f8ec5b9e5ff7e41fe"


def tables(placement, layer, device):
    raw = placement.read_bytes()
    assert sha256(raw).hexdigest() == PLACEMENT_SHA256
    row = json.loads(raw)["physical_to_logical_map"][layer]
    by_expert = defaultdict(list)
    for slot, expert in enumerate(row):
        by_expert[expert].append(slot)
    count = torch.tensor([len(by_expert[k]) for k in range(384)], device=device, dtype=torch.int32)
    maximum = max(map(len, by_expert.values()))
    slots = torch.tensor([by_expert[k] + [-1] * (maximum - len(by_expert[k])) for k in range(384)],
                         device=device, dtype=torch.int32)
    return count, slots


def compare(rows, dtype, device, count, slots):
    ids = (torch.arange(rows * 6, device=device, dtype=torch.int32) % 385 - 1).to(dtype).reshape(rows, 6)
    draws = (torch.arange(rows * 6, device=device, dtype=torch.int32) * 1597 % 65536).reshape(rows, 6)

    def reference():
        flat = ids.flatten()
        choice = draws.reshape(-1) % count[flat]
        return slots[flat, choice].to(dtype).view_as(ids)

    def fused():
        return remap(ids, draws, count, slots)

    for _ in range(3):
        assert torch.equal(reference(), fused())
        draws.add_(211).remainder_(65536)
    expected = reference()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = fused()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(result, expected)
    draws.add_(113).remainder_(65536)
    ids[0] = torch.tensor([15, -1, 88, 125, 191, 383], device=device, dtype=dtype)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(result, reference())
    arms = (("stock", reference), ("fused", fused))
    stamps = defaultdict(list)
    for repeat in range(12):
        for label, op in arms if repeat % 2 == 0 else reversed(arms):
            torch.npu.synchronize()
            before = torch.npu.Event(enable_timing=True)
            after = torch.npu.Event(enable_timing=True)
            before.record()
            started = monotonic_ns()
            for _ in range(20):
                output = op()
            host_us = (monotonic_ns() - started) / 20000
            after.record()
            after.synchronize()
            assert output.shape == ids.shape
            stamps[label].append((host_us, before.elapsed_time(after) * 50))
    return {"rows": rows, "dtype": str(dtype), "changed_input_graph": True,
            "measurements": {k: {"enqueue_us_median": median(n[0] for n in values),
                                 "device_us_median": median(n[1] for n in values),
                                 "windows": values} for k, values in stamps.items()}}


def dispatch_from(path):
    source = ast.parse(path.read_bytes(), filename=str(path))
    function, = (node for node in source.body if isinstance(node, ast.FunctionDef)
                 and node.name == "_topk_ids_logical_to_physical_dynamic")
    scope = {"torch": torch, "os": os, "Optional": Optional, "ExpertLocationDispatchInfo": object}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[function.name]


def verify_binding(original, candidate, count, slots, device):
    baseline, overlay = dispatch_from(original), dispatch_from(candidate)
    info = SimpleNamespace(num_physical_experts=400, rank_invariant=False,
                           partial_logical_to_all_physical_map_num_valid=count,
                           partial_logical_to_all_physical_map=slots)
    results = []
    os.environ["SGLANG_TASK18_FUSED_EPLB"] = "1"
    for rows, width, invariant in ((32, 6, False), (256, 6, False), (2048, 6, False),
                                   (32, 6, True), (32, 3, False)):
        info.rank_invariant = invariant
        ids = (torch.arange(rows * width, device=device, dtype=torch.int32) % 385 - 1).reshape(rows, width)
        torch.npu.manual_seed(1809)
        expected = baseline(ids, info)
        next_base = torch.randint(0, 65536, (61,), dtype=torch.int32, device=device)
        torch.npu.manual_seed(1809)
        actual = overlay(ids, info)
        next_overlay = torch.randint(0, 65536, (61,), dtype=torch.int32, device=device)
        assert torch.equal(expected, actual) and torch.equal(next_base, next_overlay)
        results.append({"rows": rows, "top_k": width, "rank_invariant": invariant, "same_next_rng_draw": True})
    return {"original_dispatch_sha256": sha256(original.read_bytes()).hexdigest(),
            "candidate_dispatch_sha256": sha256(candidate.read_bytes()).hexdigest(), "cases": results}


def run(placement, output, dispatch=None):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    count, slots = tables(placement, 9, device)
    result = [compare(rows, dtype, device, count, slots)
              for rows in (32, 256, 2048) for dtype in (torch.int32, torch.int64)]
    payload = {"source_placement_sha256": PLACEMENT_SHA256, "layer": 9, "cases": result,
               "scope": "Remap arithmetic with identical precomputed random draws. Asynchronous dispatch is outside this timing."}
    if dispatch:
        payload["binding"] = verify_binding(*dispatch, count, slots, device)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dispatch", type=Path, nargs=2)
    args = parser.parse_args()
    run(args.placement, args.output, args.dispatch)
