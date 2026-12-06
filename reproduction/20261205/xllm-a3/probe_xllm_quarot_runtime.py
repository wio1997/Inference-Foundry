"""Validate the packaged xLLM rotation and Engram gate against real QuaRot."""

import argparse
import ast
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file


def extract(path, names):
    tree = ast.parse(Path(path).read_text())
    selected = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in selected) == sorted(names)
    context = {"torch": torch, "_ENGRAM_GATE_CLAMP": 1e-6, "cast": lambda _, x: x, "nn": torch.nn}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), context)
    return context


def compare(expected, actual):
    expected_f32, actual_f32 = expected.float(), actual.float()
    return {
        "equal":torch.equal(expected, actual),
        "different_elements":int((expected != actual).sum().cpu()),
        "max_abs":float((expected_f32-actual_f32).abs().max().cpu()),
    }


def test_draft_rotation(source, hidden, whole, block):
    def capture(path):
        tree = ast.parse(path.read_text())
        statement, = (n for n in ast.walk(tree) if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "rotation is not None"
                       and any("rotation.T" in ast.unparse(i) and "hidden" in ast.unparse(i) for i in n.body))
        return compile(ast.Module(body=[statement], type_ignores=[]), str(path), "exec")
    dtype = hidden.dtype
    model = SimpleNamespace(norm=SimpleNamespace(weight=SimpleNamespace(dtype=dtype)), dtype=dtype)
    values = {}
    for name in ("qwen3.py", "glm5_dspark.py"):
        reference = {"hidden":hidden, "rotation":whole.T, "self":model}
        after = {"hidden":hidden, "rotation":block.T, "self":model}
        exec(capture(source/"base"/name), reference)
        exec(capture(source/"candidate"/name), after)
        values[name] = compare(reference["hidden"], after["hidden"])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--npu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    device = "npu:0" if args.npu else "cpu"
    source = args.source
    baseline = extract(source/"base/deepseek_v41_engram.py", {"_apply_gate"})
    candidate = extract(source/"candidate/deepseek_v41_engram.py", {"_apply_gate","_compact_quarot_rotation"})
    rotation = load_file(args.checkpoint, device="cpu")["global_rotation"]
    block = candidate["_compact_quarot_rotation"](rotation)
    assert block.shape == (32,32)
    mutated = torch.eye(64,64)
    mutated[1,33] = 0.5
    assert candidate["_compact_quarot_rotation"](mutated) is mutated
    mutated = torch.eye(64,64)
    mutated[33,33] = 0.5
    assert candidate["_compact_quarot_rotation"](mutated) is mutated
    assert candidate["_compact_quarot_rotation"](torch.eye(31)).shape == (31,31)
    whole = rotation.T.contiguous().to(device=device, dtype=torch.float32)
    block = block.T.contiguous().to(device=device, dtype=torch.float32)
    generator = torch.Generator().manual_seed(181219)
    rows, streams, width = 129, 4, whole.size(0)
    hidden = torch.randn(rows,streams,width,generator=generator).bfloat16().to(device)
    projected = (torch.randn(rows,(streams+1)*width,generator=generator)*0.5).bfloat16().to(device)
    q_weight = (torch.randn(streams,width,generator=generator) * 0.3 + 1).bfloat16().to(device)
    k_weight = (torch.randn(streams,width,generator=generator) * 0.3 + 1).bfloat16().to(device)
    keep = torch.arange(rows, device=device) % 7 != 3
    ref = SimpleNamespace(gate_unrotate=whole, eps=1e-6, q_weight=q_weight, k_weight=k_weight)
    trial = SimpleNamespace(gate_unrotate=block, eps=1e-6, q_weight=q_weight, k_weight=k_weight)
    reference_heads = extract(source/"base/base.py", {"compute_logits"})
    new_heads = extract(source/"candidate/base.py", {"compute_logits"})

    class Head:
        weight = torch.empty(0, dtype=hidden.dtype)
        def __call__(self, value):
            return value

    old_head = SimpleNamespace(_lm_head_rotation=whole.T, lm_head=Head())
    new_head = SimpleNamespace(_lm_head_rotation=block.T, lm_head=old_head.lm_head)
    selected = torch.arange(0, rows, 3, dtype=torch.long, device=device)
    logits = compare(reference_heads["compute_logits"](old_head, hidden[:,0,:], selected),
                     new_heads["compute_logits"](new_head, hidden[:,0,:], selected))
    rotation_diff = compare(hidden.float() @ whole, (hidden.float().reshape(-1,32) @ block).reshape_as(hidden))
    gates = {}
    for mode, mask in (("none", None),("per_token", keep),("scalar_false", torch.tensor(False, device=device))):
        gates[mode] = compare(baseline["_apply_gate"](ref,hidden,projected,mask),
                              candidate["_apply_gate"](trial,hidden,projected,mask))
    result = {"device":device,"real_width":width,"rows":rows,"hidden_streams":streams,
              "false_block_representations_rejected":True,"fp32_rotation":rotation_diff,
              "bf16_engram":gates,"shared_logits_bf16":logits,
              "draft_embeddings_bf16":test_draft_rotation(source,hidden[:,0,:],whole,block)}
    if args.npu:
        def measure(method, layer):
            method(layer,hidden,projected,keep)
            torch.npu.synchronize()
            before=torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            times=[]
            for _ in range(5):
                begin,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                begin.record()
                data=method(layer,hidden,projected,keep)
                end.record()
                torch.npu.synchronize()
                times.append(begin.elapsed_time(end))
                del data
            return {"median_ms":statistics.median(times),"peak_extra_bytes":torch.npu.max_memory_allocated()-before}
        result["engram_operator"] = {
            "dense_rotation":measure(baseline["_apply_gate"],ref),
            "block32_rotation":measure(candidate["_apply_gate"],trial),
        }
    print(json.dumps(result), flush=True)
    assert all(v["max_abs"] <= 0.015625 for v in result["bf16_engram"].values())
    assert result["shared_logits_bf16"]["max_abs"] <= 0.015625
    assert all(v["max_abs"] <= 0.015625 for v in result["draft_embeddings_bf16"].values())


if __name__ == "__main__":
    main()
