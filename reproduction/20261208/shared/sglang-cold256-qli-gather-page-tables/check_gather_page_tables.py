"""Compare complete virtual-page preparation for representative C1 shapes."""

import argparse
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median

import torch


FIELDS = ("logical", "physical", "virtual_candidates", "used_keys", "cu_query")


def fixture(rows, end, width, kind, device):
    seed = torch.Generator().manual_seed(rows + end + width)
    pages = (end + 15) // 16
    table = torch.randperm((end + 127) // 128, generator=seed).to(torch.int32).unsqueeze(0)
    if kind == "empty":
        candidates = torch.full((rows, 1, width), -1, dtype=torch.int32)
    elif kind == "sparse":
        candidates_per_group = max(1, int(pages * .165))
        chosen = torch.randperm(pages, generator=seed)[:candidates_per_group]
        shifts = torch.arange(rows // 4).repeat_interleave(4).view(-1, 1, 1)
        draws = torch.randint(candidates_per_group, (rows, 1, width), generator=seed)
        half = torch.randint(2, (rows, 1, width), generator=seed)
        candidates = (((chosen[draws] + shifts * 13) % pages) * 2 + half).to(torch.int32)
    else:
        candidates = torch.randint(-1, (end + 7) // 8 + 1, (rows, 1, width),
                                   dtype=torch.int32, generator=seed)
    # Keep explicit repetitions, invalid positions, and the first page.
    if kind != "empty" and width >= 4:
        candidates[:, :, :4] = torch.tensor([-1, 0, 0, (end + 7) // 8], dtype=torch.int32)
    return candidates.to(device), table.to(device)


def timing(fn, repeats):
    results = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        results.append(start.elapsed_time(stop))
    assert all(t > 0 for t in results)
    return median(results)


def check(reference_file, alternative_file, device):
    old = run_path(str(reference_file))["virtual_pages"]
    new = run_path(str(alternative_file))["virtual_pages"]
    os.environ["SGLANG_QLI_VIRTUAL_GATHER_PAGE_TABLE"] = "1"
    cases = [
        (4, 17, 4, "uniform"),
        (4, 77, 8, "empty"),
        (20, 16402, 128, "empty"),
        (32, 17411, 128, "uniform"),
        (32, 196608, 2048, "sparse"),
    ]
    if device == "npu":
        cases += [
            (2048, 196608, 2048, "uniform"),
            (2048, 262144, 2048, "sparse"),
            (2048, 262137, 2048, "sparse"),
        ]
    results = []
    for rows, end, width, kind in cases:
        candidates, table = fixture(rows, end, width, kind, device)

        def before():
            return old(candidates, table, end)

        def after():
            return new(candidates, table, end)

        a, b = before(), after()
        for field in FIELDS:
            assert torch.equal(getattr(a, field), getattr(b, field)), (rows, end, field)
        assert a.group_capacity == b.group_capacity
        record = dict(rows=rows, causal_end=end, candidate_blocks=width, distribution=kind,
                      exact_fields=[*FIELDS, "group_capacity"])
        if device == "npu" and rows == 2048:
            timings = [[], []]
            arms = (before, after)
            for order in ((0, 1), (1, 0)):
                for arm in order:
                    timings[arm].append(timing(arms[arm], 6))
            record.update(baseline_ms=median(timings[0]), candidate_ms=median(timings[1]))
        results.append(record)
    return {
        "scope": "Original selected virtual-page preparation and gather writer on matched synthetic inputs.",
        "device": device, "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_file", type=Path)
    parser.add_argument("alternative_file", type=Path)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # Load the Ascend device registration.

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    result = json.dumps(check(args.reference_file, args.alternative_file, args.device), indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(result)
    print(result, end="")
