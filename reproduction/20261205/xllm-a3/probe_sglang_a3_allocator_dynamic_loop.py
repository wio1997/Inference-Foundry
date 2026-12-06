"""Check exact A3 allocator output and Triton cache reuse across token budgets."""

import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.alloc_extend_kernel


def reference(prefix, end, last, free, page_size):
    result, consumed_pages = [], 0
    for before, after, previous in zip(prefix, end, last):
        partial_end = min(before + (-before % page_size), after)
        result.extend(range(previous + 1, previous + 1 + partial_end - before))
        for page_start in range(partial_end, after, page_size):
            page = free[consumed_pages]
            result.extend(range(page * page_size, page * page_size + min(page_size, after - page_start)))
            consumed_pages += 1
    return result


def run(op, prefix, end, last_dtype, bound):
    page_size = 128
    last = [128 * (500 + i) + (n - 1) % 128 if n else -1 for i, n in enumerate(prefix)]
    free = list(range(311, 31, -1))
    device = "npu:0"
    t = lambda x, dtype: torch.tensor(x, dtype=dtype, device=device)
    result = torch.full((sum(b-a for a, b in zip(prefix, end)),), -12345, dtype=torch.int64, device=device)
    bs = len(prefix)
    op[(bs,)](t(prefix, torch.int32), t(end, torch.int32), t(last, last_dtype), t(free, torch.int64),
             result, 1 << (bs - 1).bit_length(), page_size, bound)
    torch.npu.synchronize()
    expected = reference(prefix, end, last, free, page_size)
    assert result.cpu().tolist() == expected, (prefix, end, last_dtype, bound)
    return len(expected)


def main():
    stage = Path(sys.argv[1])
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    assert not list(cache.glob("*/alloc_extend_kernel.npubin"))
    torch.npu.set_device(0)
    original = load("original_a3_allocator", stage / "original.py")
    candidate = load("candidate_a3_allocator", stage / "candidate.py")
    found = lambda: set(cache.glob("*/alloc_extend_kernel.npubin"))
    prefix = [0, 127, 1024, 262140]
    end = [3072, 271, 5124, 262144]
    counts = {}
    for name, kernel in (("original", original), ("candidate", candidate)):
        before = found()
        run(kernel, prefix, end, torch.int64, 8192)
        first = found()
        run(kernel, prefix, end, torch.int64, 16384)
        second = found()
        counts[name] = {
            "first_binary_count": len(first - before),
            "extra_binaries_after_changing_only_bound": len(second - first),
        }
    assert counts["original"] == {"first_binary_count": 1, "extra_binaries_after_changing_only_bound": 1}
    assert counts["candidate"] == {"first_binary_count": 1, "extra_binaries_after_changing_only_bound": 0}
    shape_checks = [
        ([127], [128], torch.int32, 1),
        ([128], [4353], torch.int64, 8192),
        ([0, 128, 127, 255], [0, 128, 256, 264], torch.int32, 256),
        ([0, 0, 1, 128, 129, 262139], [1, 3, 36, 130, 228, 262143], torch.int64, 256),
    ]
    row_checks = [run(candidate, *case) for case in shape_checks]
    print(json.dumps({"exact_output": True, "exact_rows_in_extra_checks": row_checks, "cache_binaries": counts}))


if __name__ == "__main__":
    main()
