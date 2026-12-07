"""Verify the opt-in Ascend Engram gate on changing ACLGraph inputs."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from probe_sglang_a3_engram_gate import load_gate, load_kernel


def check(original, gate, called, rows, weight_type):
    device = torch.device("npu:0")
    x = (torch.randn((rows, 4, 5120), device=device) * 0.25).bfloat16()
    kv = (torch.randn((rows, 5 * 5120), device=device) * 0.25).bfloat16()
    q_weight = torch.ones((4, 5120), dtype=weight_type, device=device)
    k_weight = torch.ones_like(q_weight)
    ids = torch.arange(rows, dtype=torch.int32, device=device).remainder(11)
    inputs = x, kv, q_weight, k_weight, 1e-6, 1e-6, ids, 3
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        gate(*inputs)
    stream.synchronize()
    previous = torch.npu.get_sync_debug_mode()
    count = len(called)
    graph = torch.npu.NPUGraph()
    try:
        torch.npu.set_sync_debug_mode(2)
        with torch.npu.graph(graph, stream=stream):
            output = gate(*inputs)
    finally:
        torch.npu.set_sync_debug_mode(previous)
    assert len(called) == count + 1

    errors = []
    for replay in range(4):
        x.copy_((torch.randn_like(x.float()) * 0.25).bfloat16())
        kv.copy_((torch.randn_like(kv.float()) * 0.25).bfloat16())
        ids.copy_(torch.arange(rows, dtype=torch.int32, device=device).add(replay).remainder(11))
        expected = original(*inputs)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        output_cpu = output.cpu()
        assert torch.isfinite(output_cpu).all()
        mask = ids.cpu() == 3
        assert torch.equal(output_cpu[mask], x.cpu()[mask])
        error = float((output_cpu.float() - expected.cpu().float()).abs().max())
        if error > 0.00390625:
            raise ValueError(f"Unexpected BF16 replay difference for {rows} rows: {error}")
        errors.append(error)
    return {"rows": rows, "weight_type": str(weight_type), "replays": 4, "strict_capture_sync_guard": True,
            "changing_input_and_image_mask": True, "max_abs_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(22617)
    reference, _ = load_gate(args.original)
    gate, called = load_gate(args.candidate / "engram.py", load_kernel(args.candidate / "engram_gate.py"))
    with torch.inference_mode():
        for rows, dtype in ((5, torch.float32), (20, torch.bfloat16), (512, torch.float32)):
            print(json.dumps(check(reference, gate, called, rows, dtype)), flush=True)
