"""Compare the pinned V4.1 Engram gate at two token chunk sizes on Ascend."""

import argparse
import ast
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch


def load_gate(path):
    tree = ast.parse(path.read_bytes())
    gate, = [item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == "_apply_gate"]
    constant, = [item for item in tree.body if isinstance(item, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "_ENGRAM_GATE_CLAMP"
                         for target in item.targets)]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[constant, gate], type_ignores=[]), str(path), "exec"), scope)
    return scope[gate.name]


def measure(run):
    times, peaks = [], []
    for _ in range(3):
        torch.npu.synchronize()
        allocated = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = run()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))
        peaks.append(torch.npu.max_memory_allocated() - allocated)
        del result
    return {"median_ms": statistics.median(times), "samples_ms": times, "extra_peak_bytes": max(peaks)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--mixed-rotation", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        torch.set_num_threads(1)
        torch.manual_seed(286194)
        device = "cpu"
        cases = (257, 1025)
    else:
        import torch_npu

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
        torch.npu.manual_seed(286194)
        device = "npu:0"
        cases = (4097, 8192)
    gate = load_gate(args.source)
    dim, streams = 5120, 4
    rotation = torch.eye(32, dtype=torch.float32)
    if args.mixed_rotation:
        rng = torch.Generator().manual_seed(32)
        rotation = torch.linalg.qr(torch.randn((32, 32), generator=rng)).Q
    model = SimpleNamespace(
        q_weight=torch.randn(streams, dim, device=device, dtype=torch.bfloat16),
        k_weight=torch.randn(streams, dim, device=device, dtype=torch.bfloat16),
        eps=1e-6,
        gate_unrotate=rotation.to(device),
    )
    for count in cases:
        hidden = torch.randn((count, streams, dim), dtype=torch.bfloat16, device=device).mul_(0.1)
        kv = torch.randn((count, (streams + 1) * dim), dtype=torch.bfloat16, device=device).mul_(0.1)
        mask = torch.arange(count, device=device) % 5 != 1

        def run(chunk):
            result = torch.empty_like(hidden)
            for start in range(0, count, chunk):
                part = slice(start, start + chunk)
                result[part].copy_(gate(model, hidden[part], kv[part], mask[part]))
            return result

        original, candidate = run(256), run(64)
        difference = (candidate.float() - original.float()).abs().max().item()
        exact = bool(torch.equal(original, candidate))
        torch.testing.assert_close(candidate, original, atol=0.0008, rtol=0.015)
        assert bool(torch.equal(candidate[~mask], hidden[~mask]))
        del original, candidate
        proof = {"rows": count, "max_abs_bf16_error": difference, "elementwise_equal": exact,
                 "device": device, "mixed_rotation": args.mixed_rotation}
        if not args.cpu:
            proof.update(rows_256=measure(lambda: run(256)), rows_64=measure(lambda: run(64)))
        if args.fused:
            from xllm_engram_fused_gate import fused_engram_gate_slice

            def fused(chunk):
                result = torch.empty_like(hidden)
                for start in range(0, count, chunk):
                    part = slice(start, start + chunk)
                    fused_engram_gate_slice(result[part], hidden[part], kv[part], model.q_weight,
                                            model.k_weight, mask[part], model.eps, model.gate_unrotate)
                return result

            expected = run(256)
            for chunk in (128, 256):
                output = fused(chunk)
                error = (output.float() - expected.float()).abs().max().item()
                torch.testing.assert_close(output, expected, atol=0.0008, rtol=0.015)
                assert torch.equal(output[~mask], hidden[~mask])
                del output
                proof[f"fused_{chunk}"] = {"max_abs_bf16_error": error, **measure(lambda: fused(chunk))}
        print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    main()
