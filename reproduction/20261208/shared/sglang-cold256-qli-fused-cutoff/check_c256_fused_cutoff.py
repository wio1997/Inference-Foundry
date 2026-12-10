"""Exercise the actual fused Triton code against both selected QLI functions."""

import argparse
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

import torch

from qli_fused_cutoff_restore import BAND_WIDTH, TOPK, fused_cutoff_restore


def inputs(groups, capacity, device):
    g = torch.Generator().manual_seed(groups * 73 + capacity)
    shape = (groups * 4, 1, BAND_WIDTH)
    values = torch.randint(-2, 16 * capacity + 3, shape, generator=g, dtype=torch.int32)
    logical = torch.randint(-1, 16000, (groups, capacity), generator=g, dtype=torch.int32)
    epsilon = 2 ** -23
    scores = [
        (1.0, 0.999), (1.0, 1.0), (1.0 + 4 * epsilon, 1.0),
        (1.0 + 5 * epsilon, 1.0), (1.0, 1.001),
        (0.0, -0.0), (2 ** -130, 0.0), (-2 ** -130, -2 ** -127),
        (float("inf"), 2.0), (1.0, float("-inf")), (float("nan"), 0.0),
        (1.0, float("nan")), (-1e25, -1e30), (-1e20, -1e23),
        (-1.0, -1.0001), (-1.0, -1.0 - epsilon),
    ]
    score_pairs = torch.tensor(
        [scores[i % len(scores)] for i in range(groups * 4)], dtype=torch.float32
    )
    values[:, 0, TOPK + 31: TOPK + 33] = score_pairs.view(torch.int32)
    values[:, 0, :4] = torch.tensor([-1, 0, 16 * capacity - 1, 16 * capacity], dtype=torch.int32)
    return values.to(device), logical.to(device)


def measure(fn, repeats):
    values = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop))
    assert all(math.isfinite(v) and v > 0 for v in values)
    return median(values)


def check(scored_sources, device, timing):
    old_guard = run_path(str(scored_sources / "qli_cutoff_guard.py"))["unsafe_score_rows"]
    old_restore = run_path(str(scored_sources / "sglang_qli_restore_virtual_indices.py"))[
        "restore_virtual_indices"
    ]
    results = []
    for groups, capacity in ((1, 1), (5, 29), (8, 140), (512, 1024)):
        values, pages = inputs(groups, capacity, device)

        def reference():
            return old_guard(values), old_restore(values[..., :TOPK].contiguous(), pages)

        def candidate():
            return fused_cutoff_restore(values, pages)

        risk, indices = reference()
        fused_risk, fused_indices = candidate()
        assert torch.equal(risk, fused_risk)
        assert torch.equal(indices, fused_indices)
        assert fused_indices.is_contiguous()
        assert fused_cutoff_restore(values[..., :TOPK], pages) is None
        entry = {"query_rows": groups * 4, "page_capacity": capacity,
                 "equal_risk_flags": risk.numel(), "equal_indices": indices.numel(),
                 "risk_rows": int(risk.sum().item())}
        if timing and groups == 512:
            # Interleave measurement order after compilation and one warmup per arm.
            old_first = measure(reference, 12)
            new_first, new_second = measure(candidate, 12), measure(candidate, 12)
            old_second = measure(reference, 12)
            entry["baseline_ms"] = median((old_first, old_second))
            entry["candidate_ms"] = median((new_first, new_second))
        results.append(entry)
    return {
        "scope": "Identical synthetic native score bands and compact page maps. "
                 "The Triton cutoff and restore are exercised together.",
        "device": device, "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored_sources", type=Path)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    assert not args.timing or args.device == "npu"
    if args.device == "npu":
        import torch_npu  # Load the Ascend device registration.

        visible = torch.npu.device_count()
        if visible != 1:
            raise RuntimeError(f"Expected one isolated NPU, found {visible}")
        torch.npu.set_device(0)
    result = json.dumps(check(args.scored_sources, args.device, args.timing), indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(result)
    print(result, end="")
