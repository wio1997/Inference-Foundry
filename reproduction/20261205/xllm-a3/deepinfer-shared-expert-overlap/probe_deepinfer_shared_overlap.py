"""Exercise the two MLP implementations with 910C tensors and ACLGraph."""

import argparse
import ast
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu


def load_methods(path):
    parsed = ast.parse(path.read_bytes())
    model = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekMoE")
    methods = {"shared_forward", "_shared_activation", "forward"}
    probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], decorator_list=[],
                               body=[node for node in model.body if getattr(node, "name", "") in methods],
                               lineno=1, col_offset=0)
    module = ast.parse("from __future__ import annotations")
    module.body.append(probe_class)
    scope = {"torch": torch, "PLATFORM": SimpleNamespace(is_ascend_910c=True),
             "envs": SimpleNamespace(DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact")}
    exec(compile(ast.fix_missing_locations(module), path.name, "exec"), scope)
    return scope["Probe"]()


def setup(model, weights, side=None, ep_probe=False):
    up, down, routed_in, routed_out = weights
    model.use_mega_moe = False
    model.use_community_moe = True
    model.has_shared = True
    model.shared_overlap_stream = side
    model.gate_forward = lambda x, meta: (None, None)
    model.community_moe = SimpleNamespace(needs_chunking=lambda **kwargs: False)
    model.shared_gate_up_proj = lambda x: x @ up
    model.shared_swiglu = lambda x: torch_npu.npu_clipped_swiglu(
        x, interleaved=False, alpha=1.0, limit=10.0, bias=0.0,
    )

    def down_projection(value, out_acc):
        assert out_acc is not None
        return out_acc.add_(value @ down)

    model.shared_down_proj = down_projection
    def routed_projection(x, *args, **kwargs):
        if not ep_probe:
            return (x @ routed_in) @ routed_out
        # Fixed equal-size sends exercise communication without changing the
        # layer code. The grouped expert kernels and real routing are separate.
        rows = x.shape[0]
        padded = torch.nn.functional.pad(x, (0, 0, 0, rows % 2))
        dispatched = torch.empty_like(padded)
        dist.all_to_all_single(dispatched, padded)
        processed = (dispatched @ routed_in) @ routed_out
        combined = torch.empty_like(processed)
        dist.all_to_all_single(combined, processed)
        return combined[:rows]

    model._forward_routed_experts = routed_projection


def capture(forward):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    previous = torch.npu.get_sync_debug_mode()
    try:
        torch.npu.set_sync_debug_mode(2)
        with torch.npu.graph(graph, stream=stream):
            result = forward()
    finally:
        torch.npu.set_sync_debug_mode(previous)
    torch.npu.current_stream().wait_stream(stream)
    return graph, result


def time_replay(graph):
    runs = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        finish = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(12):
            graph.replay()
        finish.record()
        finish.synchronize()
        runs.append(start.elapsed_time(finish) / 12)
    return median(runs)


def check(rows, models, ep_probe):
    inputs = torch.empty((rows, 5120), dtype=torch.bfloat16, device="npu")
    inputs.copy_((torch.randn(rows, 5120) * 0.1).bfloat16())
    decode = SimpleNamespace(is_prompt=False, valid_token_mask=None)
    prefill = SimpleNamespace(is_prompt=True, valid_token_mask=None)
    original, candidate = models
    expected = original.forward(inputs, inputs, decode).cpu()
    assert torch.equal(candidate.forward(inputs, inputs, decode).cpu(), expected)
    assert torch.equal(candidate.forward(inputs, inputs, prefill).cpu(), expected)
    baseline, baseline_output = capture(lambda: original.forward(inputs, inputs, decode))
    overlap, overlap_output = capture(lambda: candidate.forward(inputs, inputs, decode))
    for _ in range(4):
        inputs.copy_((torch.randn(rows, 5120) * 0.1).bfloat16())
        baseline.replay()
        overlap.replay()
        torch.npu.synchronize()
        reference = baseline_output.cpu()
        assert torch.isfinite(reference).all().item()
        assert torch.equal(overlap_output.cpu(), reference)
    return {
        "rows": rows, "replays": 4, "exact": True, "strict_capture_sync_guard": True,
        "synthetic_routed_path": True, "hccl_all_to_all_legs": 2 if ep_probe else 0,
        "rank": dist.get_rank() if ep_probe else 0,
        "original_replay_median_ms": time_replay(baseline),
        "overlap_replay_median_ms": time_replay(overlap),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--ep-probe", action="store_true")
    args = ap.parse_args()
    assert torch.npu.device_count() == (2 if args.ep_probe else 1)
    rank = int(os.environ["LOCAL_RANK"]) if args.ep_probe else 0
    torch.npu.set_device(rank)
    if args.ep_probe:
        dist.init_process_group("hccl")
    torch.set_num_threads(1)
    torch.manual_seed(18231 + rank)
    with torch.inference_mode():
        weights = [
            (torch.randn(shape, dtype=torch.float32) * 0.01).bfloat16().npu()
            for shape in ((5120, 4608), (2304, 5120), (5120, 2304), (2304, 5120))
        ]
        models = [load_methods(path) for path in (args.reference, args.candidate)]
        setup(models[0], weights, ep_probe=args.ep_probe)
        setup(models[1], weights, torch.npu.Stream(), ep_probe=args.ep_probe)
        for rows in (5, 20, 64):
            print(json.dumps(check(rows, models, args.ep_probe)), flush=True)
    if args.ep_probe:
        dist.destroy_process_group()
