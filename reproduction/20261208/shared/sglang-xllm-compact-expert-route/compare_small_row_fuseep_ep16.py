"""Measure the incumbent FuseEP and compact xLLM path on one A3 fixture."""

import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist
import torch_npu

from probe_compact_dispatch_ep16 import (
    AMPLITUDES, EP, HIDDEN, PER_RANK, ROW_COUNTS, TOPK, active_row, create_weights,
    expected_counts, expert_for, swiglu,
)


INCUMBENT_SLOTS = PER_RANK + 1
INCUMBENT_BINDING = "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18"
INCUMBENT_PROVIDER = "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea"
COMPACT_BINDING = "5a9147582a8e0ff080b5b98f4d7aae7709c6f26930cbf145c6fc990054632115"


def load_operators(incumbent, provider, compact):
    for path, expected in ((incumbent, INCUMBENT_BINDING), (provider, INCUMBENT_PROVIDER), (compact, COMPACT_BINDING)):
        assert sha256(path.read_bytes()).hexdigest() == expected
    os.environ["SGLANG_DSV41_FUSED_MOE_OPAPI"] = str(provider)
    torch.ops.load_library(str(incumbent))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == provider.resolve()
    sys.path.insert(0, str(compact.parent))
    module = importlib.import_module("task18_compact_dispatch_probe")
    assert Path(module.__file__).resolve() == compact.resolve() and module.available()
    return module


def time_arms(arms):
    samples = {name: [] for name, _ in arms}
    for window in range(12):
        for name, call in arms if window % 2 == 0 else reversed(arms):
            dist.barrier()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(3):
                call()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / 3)
    return {name: {"median_ms": median(values), "samples_ms": values} for name, values in samples.items()}


def compare_case(rows, rank, group, comm_name, device, module, compact_weights, incumbent_weights):
    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    x[:, 0] = torch.tensor([AMPLITUDES[row % len(AMPLITUDES)] for row in range(rows)], device=device)
    compact_ids = torch.tensor([[expert_for(rank, row, j) for j in range(TOPK)] for row in range(rows)],
                               dtype=torch.int32, device=device)
    incumbent_ids = compact_ids + torch.div(compact_ids, PER_RANK, rounding_mode="floor")
    active = torch.tensor([active_row(rank, row, rows) for row in range(rows)], dtype=torch.bool, device=device)
    probs = active[:, None].expand(rows, TOPK).to(torch.float32) / TOPK
    incumbent_ids.masked_fill_(~active[:, None], 0)
    compact_ids.masked_fill_(~active[:, None], 0)
    invalid = ~active[:, None]
    w13, scale13, w2, scale2 = incumbent_weights

    def incumbent():
        out = torch.zeros_like(x)
        counts = torch.empty((INCUMBENT_SLOTS,), device=device, dtype=torch.int32)
        torch.ops.sglang_dsv41_fused.dispatch(
            x, w13, w2, incumbent_ids, scale13, scale2, probs, comm_name,
            rows * EP * TOPK, 10.0, EP, active, out, counts,
        )
        return out, counts

    def compact():
        out, counts = module.dispatch(x, compact_ids, *compact_weights, probs, active, comm_name, rank)
        out.masked_fill_(invalid, 0)
        return out, counts

    dist.barrier(group=group)
    reference, reference_counts = incumbent()
    result, counts = compact()
    torch.npu.synchronize()
    expected = expected_counts(rows)[rank * PER_RANK:(rank + 1) * PER_RANK]
    assert reference_counts.cpu().tolist() == expected + [0]
    assert counts.cpu().tolist() == expected
    expected_output = torch.tensor([swiglu(AMPLITUDES[row % len(AMPLITUDES)], True)
                                    if active_row(rank, row, rows) else 0.0 for row in range(rows)], device=device)
    for tensor in (reference, result):
        torch.testing.assert_close(tensor[:, 0].float(), expected_output, rtol=0.02, atol=0.5)
        assert not torch.count_nonzero(tensor[:, 1:]).item()
    error = (reference.float() - result.float()).abs().max().item()
    return {"rows": rows, "paired_max_absolute_error": error,
            "timings": time_arms((("incumbent", incumbent), ("compact", compact)))}


def run(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    module = load_operators(args.incumbent, args.provider, args.compact)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    assert dist.get_world_size(group) == EP
    name = group._get_backend(device).get_hccl_comm_name(rank)
    a, a_scale, b, b_scale = create_weights(torch, torch_npu, "packed", device, experts=INCUMBENT_SLOTS)

    def pack_scales(scales):
        return [scale.view(torch.int32).to(torch.int64).flatten() for scale in scales]

    incumbent_weights = a, pack_scales(a_scale), b, pack_scales(b_scale)
    compact_weights = create_weights(torch, torch_npu, "per-expert", device)
    result = [compare_case(rows, rank, group, name, device, module, compact_weights, incumbent_weights)
              for rows in ROW_COUNTS]
    dist.barrier()
    dist.destroy_process_group()
    receipt = args.output / f"rank-{rank:02}.json"
    receipt.write_text(json.dumps({"rank": rank, "cases": result}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("provider", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
