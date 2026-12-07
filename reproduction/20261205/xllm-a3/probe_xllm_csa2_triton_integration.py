"""Compare the usable CSA2 donor entry with the selected BF16 Torch path."""

import ast
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import torch
import torch_npu


def load(path, names):
    tree = ast.parse(path.read_bytes())
    nodes = [n for n in tree.body if (
        isinstance(n, ast.FunctionDef) and n.name in names
        or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_NEG_INF_FLOOR" for t in n.targets)
    )]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def stats(fn):
    values, peaks = [], []
    for _ in range(3):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        torch.npu.synchronize()
        values.append(a.elapsed_time(b))
        peaks.append(torch.npu.max_memory_allocated() - before)
        del out
    return {"median_ms": statistics.median(values), "samples_ms": values, "extra_peak_bytes": max(peaks)}


def main():
    stage = Path(sys.argv[1])
    p = stage / "candidate/xllm/python/attention"
    name = "xllm.python.attention.csa2_prefill_triton"
    spec = importlib.util.spec_from_file_location(name, p / "csa2_prefill_triton.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    base = load(stage / "original.py", {"_csa2_selected_prefill_tile", "_csa2_prefill_probabilities_"})
    candidate = load(p / "csa2_attention.py", {"_csa2_triton_selected_prefill_tile", "_csa2_selected_prefill_indices"})
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(89721)
    device = "npu:0"
    scale = 512 ** -0.5
    output = []
    for rows, keys, use_sinks, tile_sizes in (
        (512, 65536, True, (512,)),
        (2048, 131072, True, (512, 1024, 2048)),
        (8192, 262144, True, (512, 1024, 2048)),
        (1025, 65536, False, (1024,)),
    ):
        width = 128
        offset = 65536 - width
        kv = torch.randn((keys + rows + width, 512), device=device, dtype=torch.bfloat16).mul_(0.25)
        q = torch.randn((rows, 16, 512), device=device, dtype=torch.bfloat16).mul_(0.25)
        start = torch.tensor(offset, device=device, dtype=torch.int64)
        positions = torch.arange(offset + width, offset + width + rows, device=device)
        offsets = torch.arange(width, device=device)
        topk = torch.randint(0, keys, (rows, 512), device=device, dtype=torch.int64).add_(rows + width)
        topk[:, 1] = topk[:, 0]
        topk[:, 2] = -1
        topk[:, 3] = kv.size(0)
        sinks = torch.randn((16,), device=device, dtype=torch.float32) if use_sinks else None

        def compute(fn, tile):
            out = torch.empty_like(q)
            for j in range(0, rows, tile):
                sl = slice(j, j + tile)
                out[sl] = fn(q[sl], kv, positions[sl], start, offsets, topk[sl], scale, sinks)
            return out

        expect = compute(base["_csa2_selected_prefill_tile"], 32)
        baseline = stats(lambda: compute(base["_csa2_selected_prefill_tile"], 32))
        variants = []
        for tile in tile_sizes:
            fn = lambda: compute(candidate["_csa2_triton_selected_prefill_tile"], tile)
            got = fn()
            torch.testing.assert_close(got, expect, rtol=0.015, atol=0.002)
            max_abs = (got.float() - expect.float()).abs().max().item()
            del got
            variants.append({"tile": tile, "max_abs_bf16_error": max_abs, **stats(fn)})
        r = {"rows": rows, "compressed_keys": keys, "sinks": use_sinks, "torch_selected": baseline, "triton_tiles": variants}
        print(json.dumps(r), flush=True)
        output.append(r)
    assert len(output) == 4


if __name__ == "__main__":
    main()
