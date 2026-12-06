#!/usr/bin/env python3
"""Measure the A3 Triton PV normalize-once candidate under identical sparse prefill inputs."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from probe_deepinfer_prefill_native_smla import case, load_module, oracle, timing


def call(module, args):
    query, key, indices, scale, sink, lengths = args
    return module.flash_mla_sparse_fwd(query, key, indices, scale, attn_sink=sink, topk_length=lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    import torch_npu

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    load_module("deepinfer.ascend_910c.ops.mqa_metadata", args.baseline_source / "mqa_metadata.py")
    baseline = load_module("task18_pv_baseline", args.baseline_source / "attention_prefill.py")
    candidate = load_module("task18_pv_normalize_once", args.candidate)
    checks = []
    for rows, topk, mixed in ((1, 128, False), (7, 640, False), (7, 640, True)):
        values = case(rows, 64, topk, 1131, mixed, device, rows + topk)
        expected, expected_lse = oracle(*values)
        old, _, old_lse = call(baseline, values)
        new, _, new_lse = call(candidate, values)
        torch.testing.assert_close(new, old, rtol=0.01, atol=0.001)
        torch.testing.assert_close(new.cpu().float(), expected, rtol=0.015, atol=0.002)
        torch.testing.assert_close(new_lse, old_lse, rtol=1e-5, atol=1e-5)
        assert torch.equal(torch.isinf(new_lse.cpu()), torch.isinf(expected_lse))
        checks.append({
            "rows": rows, "topk": topk, "mixed_valid_lengths": mixed,
            "max_candidate_to_fp32_abs_error": (new.cpu().float() - expected).abs().max().item(),
            "output_exact_to_triton_baseline": torch.equal(new, old),
            "lse_equivalent_to_triton_baseline": True,
        })
    measurements = []
    for rows, keys in ((512, 16384), (2048, 65536)):
        values = case(rows, 64, 640, keys, False, device, rows + keys)
        old, _, old_lse = call(baseline, values)
        new, _, new_lse = call(candidate, values)
        torch.testing.assert_close(new, old, rtol=0.01, atol=0.001)
        torch.testing.assert_close(new_lse, old_lse, rtol=1e-5, atol=1e-5)
        before = timing(call, (baseline, values), 2)
        middle = timing(call, (candidate, values), 4)
        after = timing(call, (baseline, values), 2)
        measurements.append({
            "rows": rows, "key_rows": keys, "heads": 64, "topk": 640,
            "baseline_before_ms": before, "candidate_ms": middle, "baseline_after_ms": after,
            "baseline_median_ms": statistics.median(before + after),
            "candidate_median_ms": statistics.median(middle),
            "max_candidate_to_baseline_abs_error": (new.float() - old.float()).abs().max().item(),
        })
    print(json.dumps({
        "scope": "One 910C logical device, synthetic data, measured synchronously after warmup.",
        "correctness_checks": checks, "paired_timings": measurements,
        "end_to_end_measured": False,
    }, indent=2))


if __name__ == "__main__":
    main()
