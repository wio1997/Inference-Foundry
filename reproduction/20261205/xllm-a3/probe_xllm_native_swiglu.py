"""Compare existing native clipped SwiGLU with the shared-expert PyTorch path."""

import argparse
import importlib.util
import json
import statistics

import torch
import torch_npu


def native(x, *, limit, fp32):
    return torch_npu.npu_clipped_swiglu(
        x.float() if fp32 else x,
        dim=-1,
        alpha=1.0,
        limit=limit,
        bias=0.0,
        interleaved=False,
    ).to(x.dtype)


def bench(op, x):
    for _ in range(3):
        op(x)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    events = []
    for _ in range(7):
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        op(x)
        b.record()
        events.append((a, b))
    torch.npu.synchronize()
    samples = [a.elapsed_time(b) for a, b in events]
    return {
        "npu_ms_median": statistics.median(samples),
        "peak_allocated_extra_bytes": torch.npu.max_memory_allocated() - before,
    }


def error(old, new):
    n = old.numel()
    same = int((old == new).sum().item())
    delta = (old.float() - new.float()).abs()
    return {
        "exact": same == n,
        "changed_elements": n - same,
        "elements": n,
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True)
    args = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location("reference", f"{args.test_dir}/probe_xllm_v41_shared_swiglu_tiles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from pathlib import Path

    root = Path(args.test_dir)
    old = module.load(root / "original.py")
    tile = module.load(root / "candidate/xllm/python/models/deepseek_v32.py")
    generator = torch.Generator().manual_seed(1017)
    reports = []
    for rows, sigma in ((5, 3.0), (513, 9.0), (4096, 3.0), (8192, 9.0)):
        x = torch.randn((rows, 4608), generator=generator).mul_(sigma).to(device="npu:0", dtype=torch.bfloat16)
        reference = old(x, 10.0)
        options = {
            "original_torch": lambda x: old(x, 10.0),
            "tiled_torch": lambda x: tile(x, 10.0),
            "native_bf16": lambda x: native(x, limit=10.0, fp32=False),
            "native_fp32": lambda x: native(x, limit=10.0, fp32=True),
        }
        results = {}
        for name, op in options.items():
            try:
                y = op(x)
                results[name] = error(reference, y)
                del y
                results[name].update(bench(op, x))
            except RuntimeError as exc:
                results[name] = {"error": str(exc).splitlines()[0]}
        reports.append({"rows": rows, "width": 4608, "sigma": sigma, "comparisons": results})
        print(json.dumps(reports[-1]), flush=True)
    assert all(row["comparisons"]["tiled_torch"].get("exact") for row in reports)


if __name__ == "__main__":
    main()
