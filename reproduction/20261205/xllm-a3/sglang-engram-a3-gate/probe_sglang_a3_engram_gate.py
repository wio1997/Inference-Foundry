"""Check the real SGLang gate dispatch and cost on one Ascend logical device."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from typing import Optional

import torch
import torch_npu  # noqa: F401


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("sglang_engram_gate_candidate", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.fused_engram_gate_npu


def load_gate(path, candidate=None):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    method, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "engram_gate")
    calls = []

    def invoke(*args):
        calls.append(args[0].shape[0])
        return candidate(*args)

    scope = {"torch": torch, "Optional": Optional, "_cuda_kernels": lambda _: False,
             "_NPU_FUSED_ENGRAM_GATE": candidate is not None, "fused_engram_gate_npu": invoke}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    return scope["engram_gate"], calls


def measure(arms):
    values = {name: [] for name in arms}
    for step in arms.values():
        step()
    torch.npu.synchronize()
    order = list(arms)
    for index in range(8):
        for name in order if index % 2 == 0 else reversed(order):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            arms[name]()
            end.record()
            end.synchronize()
            values[name].append(start.elapsed_time(end))
    return {name: {"median_ms": median(samples), "samples_ms": samples} for name, samples in values.items()}


def check(reference, candidate, calls, rows, has_ids, weight_type):
    device = "npu:0"
    hidden = (torch.randn((rows, 4, 5120), device=device) * 0.25).bfloat16()
    key_value = (torch.randn((rows, 5 * 5120), device=device) * 0.25).bfloat16()
    query_weight = (0.75 + torch.rand((4, 5120), device=device) * 0.5).to(weight_type)
    key_weight = (0.75 + torch.rand((4, 5120), device=device) * 0.5).to(weight_type)
    ids = torch.arange(rows, device=device, dtype=torch.int32).remainder(13) if has_ids else None
    args = hidden, key_value, query_weight, key_weight, 1e-6, 1e-6, ids, 7 if has_ids else None
    count = len(calls)
    expected = reference(*args)
    actual = candidate(*args)
    assert len(calls) == count + 1
    if has_ids:
        mask = ids.cpu() == 7
        assert torch.equal(actual.cpu()[mask], hidden.cpu()[mask])
    difference = (actual.float() - expected.float()).abs()
    error = float(difference.max().cpu())
    if error > 0.00390625 or not torch.isfinite(actual).all().item():
        raise ValueError(f"Unexpected BF16 difference for {rows} rows: {error}")
    print(json.dumps({"rows": rows, "hidden": 5120, "hc_mult": 4, "image_id_mask": has_ids,
                      "weight_type": str(weight_type), "max_abs_error": error,
                      "reference_torch": "engram.py", "npu_dispatch": True,
                      "device_timing": measure({"original": lambda: reference(*args),
                                               "candidate": lambda: candidate(*args)})}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("The gate probe needs one leased logical NPU")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(4806)
    reference, _ = load_gate(args.original)
    candidate, calls = load_gate(args.candidate / "engram.py", load_kernel(args.candidate / "engram_gate.py"))
    with torch.inference_mode():
        for rows, masked, dtype in ((5, True, torch.float32), (20, False, torch.bfloat16),
                                    (512, True, torch.float32), (2048, False, torch.bfloat16),
                                    (8192, False, torch.float32)):
            check(reference, candidate, calls, rows, masked, dtype)
