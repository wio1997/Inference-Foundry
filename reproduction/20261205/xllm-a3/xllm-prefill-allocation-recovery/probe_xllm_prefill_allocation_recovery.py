"""Check the exact xLLM Engram projection and KV QDQ memory recovery paths."""

import argparse
import ast
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch


def methods(path, names, constants=(), owner=None, imported=None):
    tree = ast.parse(path.read_bytes())
    files = [node for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)]
    members = tree.body
    if owner is not None:
        cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
        members = cls.body
    functions = [node for node in members if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    files.extend(functions)
    scope = {"torch": torch, "in_acl_graph": lambda: False, **(imported or {})}
    exec(compile(ast.Module(body=files, type_ignores=[]), str(path), "exec"), scope)
    return scope


def measure(call, make_input=lambda: None):
    elapsed, peaks = [], []
    for _ in range(3):
        inp = make_input()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        value = call(inp)
        end.record()
        torch.npu.synchronize()
        elapsed.append(start.elapsed_time(end))
        peaks.append(torch.npu.max_memory_allocated() - before)
        del value, inp
    return {"median_ms": statistics.median(elapsed), "samples_ms": elapsed, "peak_extra_bytes": max(peaks)}


def projection(source, device):
    scope = methods(source, {"forward", "_apply_gate", "_forward_tiled_projection"}, {"_ENGRAM_GATE_CLAMP"},
                    owner="Engram")
    dim, streams, columns, column_width = (64, 4, 4, 8) if device == "cpu" else (5120, 4, 24, 256)
    model = SimpleNamespace(
        q_weight=torch.randn((streams, dim), dtype=torch.bfloat16, device=device),
        k_weight=torch.randn((streams, dim), dtype=torch.bfloat16, device=device),
        eps=1e-6, eager_gate_rows=64, gate_unrotate=torch.eye(32, device=device),
        wkv=torch.nn.Linear(columns * column_width, (streams + 1) * dim, bias=False,
                            device=device, dtype=torch.bfloat16),
        embed=lambda x: x,
    )
    model._apply_gate = lambda *args: scope["_apply_gate"](model, *args)
    model._forward_tiled_projection = lambda *args: scope["_forward_tiled_projection"](model, *args)
    cases = (4097,) if device == "cpu" else (4097, 8192)
    for count in cases:
        hidden = torch.randn((count, streams, dim), dtype=torch.bfloat16, device=device).mul_(0.1)
        rows = torch.randn((count, columns, column_width), dtype=torch.bfloat16, device=device).mul_(0.1)
        mask = torch.arange(count, device=device).remainder(5) != 2

        def call(tiled):
            model.eager_tiled_projection = tiled
            if tiled and device == "cpu":
                return scope["_forward_tiled_projection"](model, hidden, rows, mask)
            return scope["forward"](model, hidden, rows, mask)

        expected, actual = call(False), call(True)
        maximum = (expected.float() - actual.float()).abs().max().item()
        exact = torch.equal(expected, actual)
        torch.testing.assert_close(actual, expected, atol=0.0008, rtol=0.015)
        assert torch.equal(actual[~mask], hidden[~mask])
        del expected, actual
        proof = {"kind": "engram", "device": device, "rows": count, "projection_input": columns * column_width,
                 "projection_output": (streams + 1) * dim, "max_abs_bf16_error": maximum, "elementwise_equal": exact}
        if device != "cpu":
            proof.update(stock=measure(lambda _: call(False)), tiled=measure(lambda _: call(True)))
        print(json.dumps(proof), flush=True)


def qdq(source, engram_source, device):
    names = {"fp8_act_qdq", "_v41_fp8_act_qdq_tiled_", "_round_e4m3", "_pow2", "_log2_ceil"}
    constants = {"_FP8_AMAX_FLOOR", "_E4M3_MAX", "_E4M3_SUBNORMAL_THRESHOLD"}
    step = "_E4M3_SUBNORMAL_STEP"
    imported = {step: methods(engram_source, set(), {step})[step]}
    f = methods(source, names, constants, imported=imported)
    for count in (4097, 16512):
        data = torch.randn((count, 512), dtype=torch.bfloat16, device=device).mul_(0.1)
        data[::127].zero_()

        def stock(x):
            return f["fp8_act_qdq"](x, 32)

        def tiled(x):
            f["_v41_fp8_act_qdq_tiled_"](x, 32)
            return x

        raw, result = stock(data), tiled(data.clone())
        assert torch.equal(raw, result)
        del raw, result
        proof = {"kind": "kv_qdq", "device": device, "rows": count, "width": 512, "elementwise_equal": True}
        if device != "cpu":
            proof.update(stock=measure(stock, data.clone), tiled=measure(tiled, data.clone))
        print(json.dumps(proof), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engram", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        torch.set_num_threads(1)
        torch.manual_seed(472620)
        device = "cpu"
    else:
        import torch_npu

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
        torch.npu.manual_seed(472620)
        device = "npu:0"
    projection(args.engram, device)
    qdq(args.model, args.engram, device)


if __name__ == "__main__":
    main()
