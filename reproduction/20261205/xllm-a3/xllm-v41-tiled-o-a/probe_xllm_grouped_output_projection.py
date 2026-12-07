"""Compare the stock and row-tiled xLLM V4.1 output-A contraction on 910C."""

import argparse
import ast
import json
from pathlib import Path
import statistics

import torch
import torch_npu


def load_projection(path):
    tree = ast.parse(path.read_bytes())
    entry, = (node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "_v41_grouped_output_projection_tiled")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[entry], type_ignores=[]), str(path), "exec"), scope)
    return scope[entry.name]


def measure(run):
    times = []
    peaks = []
    for _ in range(3):
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = run()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))
        peaks.append(torch.npu.max_memory_allocated() - before)
        del output
    return {"median_ms": statistics.median(times), "samples_ms": times, "peak_extra_bytes": max(peaks)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(60261)
    candidate = load_projection(args.source)
    device = "npu:0"
    group_count, width, rank = 2, 4096, 1024
    weight = torch.randn((group_count, rank, width), dtype=torch.bfloat16, device=device).mul_(0.021)
    for row_count in (1025, 8192, 16512):
        data = torch.randn((row_count, group_count, width), dtype=torch.bfloat16, device=device).mul_(0.03)
        stock = lambda: torch.einsum("tgd,grd->tgr", data, weight)
        tiled = lambda: candidate(data, weight)
        old, new = stock(), tiled()
        maximum = (old.float() - new.float()).abs().max().item()
        different = (old != new).sum().item()
        exact = bool(torch.equal(old, new))
        finite = bool(torch.isfinite(new).all().item())
        torch.testing.assert_close(new, old, rtol=0.015, atol=0.0008)
        del old, new
        result = {"rows": row_count, "groups": group_count, "input_group_width": width, "rank": rank,
                  "elementwise_equal": exact, "different_elements": different, "finite": finite,
                  "max_abs_bf16_error": maximum, "within_fixture_tolerance": True,
                  "stock": measure(stock), "row_tiled": measure(tiled)}
        print(json.dumps(result), flush=True)
        assert finite


if __name__ == "__main__":
    main()
