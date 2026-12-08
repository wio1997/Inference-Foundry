"""Check the fused rotated-basis Engram gate on one Ascend NPU."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu  # noqa: F401
import triton


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timings(arms):
    for run in arms.values():
        run()
    torch.npu.synchronize()
    samples = {name: [] for name in arms}
    order = list(arms)
    for index in range(8):
        for name in (order if index % 2 == 0 else reversed(order)):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            arms[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    return {name: {"median_ms": median(values), "samples_ms": values} for name, values in samples.items()}


def inspect_rounding(args, rotation, kernel):
    x, kv, qw, kw, eps, clamp_value, ids, image_id = args
    shape_limit = 1024
    max_fp32_error = 0.0
    total_bf16_different = 0
    max_bf16_error = 0.0
    different_by_more_than_one_step = 0
    for first in range(0, x.shape[0], shape_limit):
        last = min(first + shape_limit, x.shape[0])
        residual = x[first:last]
        packed = kv[first:last]
        chunk_ids = None if ids is None else ids[first:last]
        size, hc, dim = residual.shape
        query = (residual.float().reshape(-1, 32) @ rotation.T).reshape(residual.shape)
        key, value = packed.split([hc * dim, dim], dim=-1)
        key = key.float().unflatten(-1, (hc, dim))
        norms = torch.rsqrt(query.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (query * (qw.float() * kw.float()) * key).sum(-1) * norms * dim**-.5
        mag = dot.abs().clamp_min(clamp_value).sqrt()
        gate = torch.sigmoid(torch.where(torch.signbit(dot), -mag, mag))
        expected = residual.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)
        if chunk_ids is not None:
            expected = torch.where((chunk_ids == image_id)[:, None, None], residual.float(), expected)
        actual = torch.empty_like(expected)
        kernel._engram_gate_kernel[(size * hc,)](
            residual, query, packed, qw, kw, residual if chunk_ids is None else chunk_ids, actual,
            0 if image_id is None else image_id, dim, hc, eps, clamp_value, triton.next_power_of_2(dim),
            chunk_ids is not None, NPU_SIGN=True, ROTATED_QUERY=True, enable_fp_fusion=False,
        )
        expected_bf16, actual_bf16 = (t.bfloat16().cpu() for t in (expected, actual))
        a = expected_bf16.view(torch.int16).to(torch.int32)
        b = actual_bf16.view(torch.int16).to(torch.int32)
        # Across zero, sign/magnitude half-word codes are not ordered. Such
        # changes are counted separately by the FP32 and absolute BF16 bounds.
        same_sign = (a < 0) == (b < 0)
        different_by_more_than_one_step += int(((a - b).abs().gt(1) & same_sign).sum())
        total_bf16_different += int((a != b).sum())
        max_bf16_error = max(max_bf16_error, (expected_bf16.float() - actual_bf16.float()).abs().max().item())
        max_fp32_error = max(max_fp32_error, (expected - actual).abs().max().item())
    return {"rows": x.shape[0], "max_fp32_difference": max_fp32_error,
            "max_bf16_difference": max_bf16_error, "bf16_different_elements": total_bf16_different,
            "same_sign_differences_over_one_bf16_step": different_by_more_than_one_step}


def check(reference, candidate, calls, rows, masked, weight_type, rotation, kernel, epilogue_only):
    device = "npu:0"
    x = (torch.randn((rows, 4, 5120), device=device) * .25).bfloat16()
    kv = (torch.randn((rows, 5 * 5120), device=device) * .25).bfloat16()
    qw = (.75 + .5 * torch.rand((4, 5120), device=device)).to(weight_type)
    kw = (.75 + .5 * torch.rand((4, 5120), device=device)).to(weight_type)
    ids = torch.arange(rows, device=device, dtype=torch.int32).remainder(13) if masked else None
    args = (x, kv, qw, kw, 1e-6, 1e-6, ids, 7 if masked else None)
    before = len(calls)
    expected = reference(*args)
    actual = candidate(*args)
    if sum(calls[before:]) != rows:
        raise ValueError(f"The rotated kernel did not handle all {rows} rows")
    if ids is not None:
        skip = ids.cpu() == 7
        if not torch.equal(actual.cpu()[skip], x.cpu()[skip]):
            raise ValueError("A masked row changed")
    error = (actual.float() - expected.float()).abs().max().item()
    bitwise = torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if epilogue_only and not bitwise:
        raise ValueError(f"The preserved-gate output differs at {rows} rows: {error}")
    if not torch.isfinite(actual).all().item() or error > .00390625:
        if not epilogue_only:
            print(json.dumps({"rounding_failure_analysis": inspect_rounding(args, rotation, kernel)}), flush=True)
        raise ValueError(f"Unexpected BF16 difference at {rows} rows: {error}")
    report = {"rows": rows, "masked": masked, "weight_dtype": str(weight_type),
              "max_abs_error": error, "bitwise_equal": bitwise, "fused_chunks": len(calls) - before}
    report["timing"] = timings({"original": lambda: reference(*args), "candidate": lambda: candidate(*args)})
    return report, args


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("original", "candidate", "kernel", "rotation"):
        p.add_argument(field, type=Path)
    p.add_argument("--epilogue-only", action="store_true")
    args = p.parse_args()
    if torch.npu.device_count() != 1:
        raise ValueError("Expected exactly one leased logical NPU")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(4806)
    original = load("engram_uva_original", args.original)
    candidate = load("engram_uva_candidate", args.candidate)
    kernel = load("sglang.kernels.ops.embeddings.engram_gate", args.kernel)
    name = "fused_rotated_engram_epilogue_npu" if args.epilogue_only else "fused_engram_gate_npu"
    actual_gate = getattr(kernel, name)
    calls = []

    def observed_gate(*items, **options):
        if args.epilogue_only:
            assert items[2].dtype == torch.float32
        else:
            assert options["original_query"].dtype == torch.float32
        calls.append(items[0].shape[0])
        return actual_gate(*items, **options)

    setattr(kernel, name, observed_gate)
    rotation = original.load_rotation(str(args.rotation), hidden_size=5120).npu()
    original._ROTATION = candidate._ROTATION = rotation
    original._GATE_CHUNK_ROWS = candidate._GATE_CHUNK_ROWS = 1024
    candidate._FUSED_ROTATED_GATE = True
    outcomes = []
    with torch.inference_mode():
        for rows, mask, dtype in ((5, True, torch.float32), (20, False, torch.bfloat16),
                                  (512, True, torch.float32), (2048, False, torch.bfloat16),
                                  (8192, False, torch.float32)):
            result, last_args = check(original.rotated_gate, candidate.rotated_gate, calls, rows, mask, dtype,
                                      rotation, kernel, args.epilogue_only)
            outcomes.append(result)
            print(json.dumps({"accepted_case": result}), flush=True)
        before = len(calls)
        candidate._FUSED_ROTATED_GATE = False
        off = candidate.rotated_gate(*last_args)
        expected = original.rotated_gate(*last_args)
        assert torch.equal(off.view(torch.int16), expected.view(torch.int16)) and len(calls) == before
        storage = torch.zeros((20, 4, 10240), device="npu:0", dtype=torch.bfloat16)
        non_contiguous = storage[..., ::2]
        mixed = (non_contiguous, *(item[:20] if i == 1 else item for i, item in enumerate(last_args[1:], 1)))
        assert not non_contiguous.is_contiguous()
        candidate._FUSED_ROTATED_GATE = True
        off = original.rotated_gate(*mixed)
        on = candidate.rotated_gate(*mixed)
        assert torch.equal(on.view(torch.int16), off.view(torch.int16)) and len(calls) == before
    print(json.dumps({"cases": outcomes, "rotation_sha256": sha256(args.rotation.read_bytes()).hexdigest(),
                      "disabled_and_noncontiguous_paths_bitwise_equal": True}, indent=2))
