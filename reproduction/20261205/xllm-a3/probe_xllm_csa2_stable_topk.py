#!/usr/bin/env python3
"""Check the exact score-index order and time the two-stage CSA2 TopK path."""

import argparse
import json
import statistics
import sys
import time
from types import ModuleType

import torch


def reference(scores, topk):
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :topk].sort(dim=-1).values


def make_scores(rows, columns, seed):
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn(rows, columns, generator=generator)
    scores[:, 3::13] = 0
    scores[:, columns // 2:] = float("-inf")
    scores[::3].fill_(0)
    scores[1::7, :columns // 2] = float("-inf")
    return scores


def elapsed(callable_):
    torch.npu.synchronize()
    start = time.perf_counter()
    callable_()
    torch.npu.synchronize()
    return round((time.perf_counter() - start) * 1000, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "npu":
        import torch_npu
        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    dev = torch.device(args.device)
    import xllm.python as runtime

    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python.attention.csa2_attention import _stable_topk_indices

    fixtures = [
        torch.tensor([[2., 0., 2., 2., float("-inf"), 0.], [float("inf"), float("nan"), float("-inf"), 9., 8., 8.]]),
        torch.full((3, 14), float("-inf")),
        make_scores(7, 128, 19),
        make_scores(64, 65536, 21),
    ]
    results = []
    for scores in fixtures:
        for k in (1, min(7, scores.shape[1]), min(512, scores.shape[1])):
            scores_dev = scores.to(dev)
            expected = reference(scores, k)
            actual = _stable_topk_indices(scores_dev, k)
            assert torch.equal(actual.cpu(), expected)
            results.append({"rows": scores.size(0), "key_columns": scores.size(1), "topk": k})
    timings = []
    if args.device == "npu":
        for key_columns in (16384, 65536, 131072):
            scores = make_scores(256, key_columns, 1812).to(dev)
            k = 512
            expected = reference(scores, k)
            actual = _stable_topk_indices(scores, k)
            assert torch.equal(actual, expected)
            before = [elapsed(lambda: reference(scores, k)) for _ in range(2)]
            trial = [elapsed(lambda: _stable_topk_indices(scores, k)) for _ in range(4)]
            after = [elapsed(lambda: reference(scores, k)) for _ in range(2)]
            timings.append({
                "rows": 256, "key_columns": key_columns, "topk": k,
                "baseline_ms": before + after, "candidate_ms": trial,
                "baseline_median_ms": statistics.median(before + after),
                "candidate_median_ms": statistics.median(trial),
            })
    print(json.dumps({
        "device": args.device, "fixtures_exact": results,
        "diagnostic_timings": timings, "model_or_service_measured": False,
    }, indent=2))


if __name__ == "__main__":
    main()
