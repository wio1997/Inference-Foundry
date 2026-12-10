"""Measure identical rotated Engram math at two row-batch sizes on one A3 device."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401


def load_gate():
    name = "engram_chunk_probe"
    spec = importlib.util.spec_from_file_location(name, Path("engram_npu_uva.py").resolve(strict=True))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(run):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    base_bytes = torch.npu.memory_allocated()
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    begin.record()
    output = run()
    end.record()
    end.synchronize()
    peak = torch.npu.max_memory_allocated() - base_bytes
    del output
    return begin.elapsed_time(end), peak


@torch.inference_mode()
def main(candidate_rows):
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.manual_seed(20261210)
    device = torch.device("npu:0")
    rows, hc, width = 16384, 4, 5120
    module = load_gate()
    rotation, _ = torch.linalg.qr(torch.randn(32, 32))
    module._ROTATION = rotation.contiguous().to(device)
    x = torch.randn((rows, hc, width), dtype=torch.bfloat16, device=device).mul_(.25)
    kv = torch.randn((rows, (hc + 1) * width), dtype=torch.bfloat16, device=device).mul_(.25)
    q = torch.rand((hc, width), device=device).add_(.5)
    k = torch.rand((hc, width), device=device).add_(.5)
    ids = torch.arange(rows, dtype=torch.int32, device=device).remainder_(13)

    for masked in (False, True):
        args = (x, kv, q, k, 1e-6, 1e-6, ids if masked else None, 7 if masked else None)

        def run(chunk):
            module._GATE_CHUNK_ROWS = chunk
            return module.rotated_gate(*args)

        a, b = run(1024), run(candidate_rows)
        equal = torch.equal(a.view(torch.int16), b.view(torch.int16))
        print(json.dumps({"rows": rows, "masked": masked, "candidate_rows": candidate_rows, "bitwise_equal": equal}), flush=True)
        assert equal
        del a, b
        times = {1024: [], candidate_rows: []}
        peaks = {1024: [], candidate_rows: []}
        for chunk in (1024, candidate_rows, candidate_rows, 1024):
            elapsed, peak = measure(lambda: run(chunk))
            times[chunk].append(elapsed)
            peaks[chunk].append(peak)
        print(json.dumps({
            "rows": rows, "masked": masked, "event_ms": times, "allocated_peak_bytes": peaks,
            "median_ms": {chunk: median(values) for chunk, values in times.items()},
        }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-rows", type=int, choices=(256, 512), default=256)
    main(parser.parse_args().candidate_rows)
