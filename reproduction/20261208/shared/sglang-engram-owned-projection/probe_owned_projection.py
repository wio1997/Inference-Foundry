"""Measure exact Engram gate parity and peak temporary allocation on 910C."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def fixture(rows, image_mask):
    dim, hc = 5120, 4
    x = torch.randn((rows, hc, dim), device="npu", dtype=torch.bfloat16) * .25
    kv = torch.randn((rows, (hc + 1) * dim), device="npu", dtype=torch.bfloat16) * .25
    q_weight = .75 + .5 * torch.rand((hc, dim), device="npu", dtype=torch.float32)
    k_weight = .75 + .5 * torch.rand((hc, dim), device="npu", dtype=torch.float32)
    ids = torch.arange(rows, device="npu", dtype=torch.int32).remainder(17) if image_mask else None
    return x, kv, (q_weight, k_weight, 1e-6, 1e-6, ids, 3 if image_mask else None)


def run_case(control, candidate, rows, image_mask):
    x, kv, parameters = fixture(rows, image_mask)
    x_original = x.clone()
    expected = control(x, kv, *parameters)
    scratch = kv.clone()
    restored = candidate(x, scratch, *parameters, owned_projection=True)
    assert restored.is_contiguous()
    assert restored.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr()
    assert torch.equal(restored.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(x.view(torch.int16), x_original.view(torch.int16))
    del x_original, expected, restored
    arms = {"fresh_allocation": [], "projection_reuse": []}
    for repeat in range(4):
        for arm in (list(arms) if repeat % 2 == 0 else list(reversed(arms))):
            scratch.copy_(kv)
            torch.npu.synchronize()
            prior = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            if arm == "fresh_allocation":
                out = control(x, scratch, *parameters)
            else:
                out = candidate(x, scratch, *parameters, owned_projection=True)
            end.record()
            end.synchronize()
            arms[arm].append({"device_ms": begin.elapsed_time(end),
                              "peak_torch_allocated_bytes": torch.npu.max_memory_allocated() - prior})
            del out
    return {"rows": rows, "image_mask": image_mask, "all_output_bits_equal": True,
            "residual_preserved": True, "projection_storage_reused": True,
            "arms": {name: {"samples": samples, "median_ms": median(r["device_ms"] for r in samples),
                            "peak_extra_mib": max(r["peak_torch_allocated_bytes"] for r in samples) / 2**20}
                     for name, samples in arms.items()}}


def fallbacks(control, candidate):
    x, kv, parameters = fixture(1025, False)
    source = kv.clone()
    out = candidate(x, source, *parameters)
    assert out.data_ptr() != source.data_ptr() and torch.equal(source, kv)
    assert torch.equal(out.view(torch.int16), control(x, kv, *parameters).view(torch.int16))
    backing = torch.empty((kv.shape[0], kv.shape[1] * 2), dtype=kv.dtype, device=kv.device)
    non_contiguous = backing[:, ::2]
    non_contiguous.copy_(kv)
    out = candidate(x, non_contiguous, *parameters, owned_projection=True)
    assert out.data_ptr() != non_contiguous.data_ptr() and torch.equal(non_contiguous, kv)
    assert torch.equal(out.view(torch.int16), control(x, non_contiguous, *parameters).view(torch.int16))
    return {"unowned": True, "noncontiguous": True}


def grad_enabled_fallback(control, candidate):
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    x, kv, parameters = fixture(1025, True)
    scratch = kv.clone()
    out = candidate(x, scratch, *parameters, owned_projection=True)
    assert out.data_ptr() != scratch.data_ptr() and torch.equal(scratch, kv)
    assert torch.equal(out.view(torch.int16), control(x, kv, *parameters).view(torch.int16))


if __name__ == "__main__":
    visible_devices = torch.npu.device_count()
    assert visible_devices == 4
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(28119)
    original, rendered = map(Path, sys.argv[1:3])
    base, reuse = load("gate_reference", original), load("gate_reuse", rendered)
    assert base._GATE_CHUNK_ROWS == reuse._GATE_CHUNK_ROWS == 1024
    cpu = torch.Generator().manual_seed(5116)
    rotation, _ = torch.linalg.qr(torch.randn((32, 32), generator=cpu))
    base._ROTATION = reuse._ROTATION = rotation.contiguous().npu()
    grad_enabled_fallback(base.rotated_gate, reuse.rotated_gate)
    with torch.no_grad():
        assert not torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        safeguards = fallbacks(base.rotated_gate, reuse.rotated_gate)
        safeguards["grad_enabled"] = True
        records = []
        for shape in ((1025, True), (8192, False), (12288, False), (16384, True)):
            result = run_case(base.rotated_gate, reuse.rotated_gate, *shape)
            records.append(result)
            print(json.dumps({"case": result["rows"], "status": "pass"}), file=sys.stderr, flush=True)
    data = {"scope": "Isolated Engram rotated gate, checkpoint-shaped tensors and fixed synthetic rotation.",
            "reference_sha256": sha256(original.read_bytes()).hexdigest(),
            "candidate_sha256": sha256(rendered.read_bytes()).hexdigest(),
            "torch_npu": torch_npu.__version__, "visible_devices": visible_devices, "used_local_device": 0,
            "measured_context": "torch.no_grad",
            "capture_query_available": hasattr(torch.npu, "is_current_stream_capturing"),
            "fallbacks": safeguards, "cases": records}
    print(json.dumps(data, indent=2, allow_nan=False))
