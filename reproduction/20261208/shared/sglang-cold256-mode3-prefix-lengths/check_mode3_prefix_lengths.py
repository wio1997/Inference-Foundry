"""Check prefix lengths and time the selected reduction replacement."""

import argparse
import json
import sys
from pathlib import Path
from runpy import run_path
from statistics import median

import torch

from qli_prefix_lengths import write_prefix_lengths


def synthesize(rows, kind, device):
    if kind == "mostly_full":
        size = torch.full((rows,), 512, dtype=torch.int32)
        size[::19] = torch.arange(size[::19].numel(), dtype=torch.int32) % 512
    else:
        size = torch.arange(rows, dtype=torch.int32) % 513
    cols = torch.arange(512, dtype=torch.int32).view(1, -1)
    return torch.where(cols < size[:, None], cols * 511, -1).to(device)


def measure(action, repeats):
    values = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        action()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop))
    assert all(value > 0 for value in values)
    return median(values)


def verify(indices, timing=False):
    reference = torch.empty((indices.shape[0], 1), device=indices.device, dtype=torch.int32)
    actual = torch.empty_like(reference)

    def before():
        torch.sum(indices >= 0, dim=-1, keepdim=True, dtype=torch.int32, out=reference)

    def after():
        assert write_prefix_lengths(indices, actual)

    before()
    after()
    assert torch.equal(reference, actual)
    result = {"rows": indices.shape[0], "exact_lengths": actual.numel(),
              "empty_rows": int((reference == 0).sum().item()),
              "full_rows": int((reference == 512).sum().item())}
    if timing:
        times = [[], []]
        arms = (before, after)
        for order in ((0, 1), (1, 0)):
            for arm in order:
                times[arm].append(measure(arms[arm], 12))
        result.update(baseline_ms=median(times[0]), prefix_ms=median(times[1]))
    return result


def check(device, finalizer_source):
    cases = [(1, "all_lengths"), (33, "all_lengths"), (513, "all_lengths"),
             (8192, "mostly_full"), (8192, "all_lengths")]
    results = []
    for rows, kind in cases:
        x = synthesize(rows, kind, device)
        result = verify(x, timing=device == "npu" and rows == 8192)
        result["distribution"] = kind
        results.append(result)
    finalizer_cases = []
    if device == "npu":
        sys.path.insert(0, str(finalizer_source.parent))
        try:
            finalize = run_path(str(finalizer_source))["prepare_indexer_indices"]
        finally:
            sys.path.pop(0)
        prng = torch.Generator().manual_seed(9817)
        payload = torch.randint(-1, 262144, (8192, 512), dtype=torch.int32, generator=prng)
        payload[::5, :24] = -1
        payload = payload.to(device)
        positions = torch.arange(262144 - 8192, 262144, device=device, dtype=torch.int32)
        for ratio in (1, 2):
            idx = finalize(payload, positions, ratio)
            assert not bool(((idx[:, 1:] >= 0) & (idx[:, :-1] < 0)).any().item())
            finalizer_cases.append({"ratio": ratio, **verify(idx, timing=True)})
    return {
        "scope": "Length calculation only. Hardware cases also use the pinned chronological finalizer.",
        "device": device, "synthetic_cases": results, "actual_finalizer_cases": finalizer_cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--finalizer-source", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # Load Ascend registration.

        assert args.finalizer_source is not None and torch.npu.device_count() == 1
        torch.npu.set_device(0)
    result = json.dumps(check(args.device, args.finalizer_source), indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(result)
    print(result, end="")
