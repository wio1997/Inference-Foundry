"""Check native 910C expert routing, clamp and replay on four HCCL ranks."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from xllm_fused_ep_layout import fused_scale_bits


HIDDEN = 5120
INTERMEDIATE = 2304
LOCAL_EXPERTS = 24
TOP_K = 6


def weights(rank, device, nz, local_experts=LOCAL_EXPERTS):
    expert = torch.arange(local_experts, device=device) + rank * local_experts
    up = torch.zeros((local_experts, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    down = torch.zeros((local_experts, INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    up[:, 0, 0] = (expert % 4 + 2).to(torch.int8)
    up[:, 0, INTERMEDIATE] = 4
    down[:, 0, 0] = 4
    scale1 = torch.full((local_experts, 2 * INTERMEDIATE), 0.25, dtype=torch.float32, device=device)
    scale2 = torch.full((local_experts, HIDDEN), 0.25, dtype=torch.bfloat16, device=device)
    if nz:
        up, down = torch_npu.npu_format_cast(up, 29), torch_npu.npu_format_cast(down, 29)
    return up, down, fused_scale_bits(scale1), fused_scale_bits(scale2)


def route(rank, rows, world, local_experts=LOCAL_EXPERTS, top_k=TOP_K):
    ids = ((rank * 23 + torch.arange(rows).unsqueeze(1) * 7 + 17 * torch.arange(top_k))
           % (world * local_experts)).to(torch.int32)
    active = (torch.arange(rows) + rank) % 3 != 0
    return ids, active if rank != world - 1 else torch.zeros_like(active)


def evaluate(rank, world, device, group, rows, weights):
    ids_host, active_host = route(rank, rows, world)
    histogram = Counter()
    for sender in range(world):
        ids, valid = route(sender, rows, world)
        histogram.update(ids[valid].flatten().tolist())
    reference_counts = [histogram[item] for item in range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)]
    scale = torch.tensor((1, 2, 3, 4, 5, 6), dtype=torch.float32).unsqueeze(0) / 21
    mask = active_host.to(device)
    ids = ids_host.to(device)
    probabilities = (scale.expand(rows, -1) * active_host.unsqueeze(1)).to(device)
    hidden = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    w1, w2, s1, s2 = weights

    def input_at(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16), dtype=torch.float32)
        selected = values[(torch.arange(rows) + rank + offset) % len(values)]
        hidden[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids_host % 4 + 2) * 0.25).clamp(max=10)
        up = selected.clamp(max=10)
        per_expert = torch.nn.functional.silu(gate) * up[:, None]
        result = (per_expert * scale).sum(dim=1) * active_host
        return result

    def dispatch():
        output, counts = torch.ops.task18_xllm_fused_ep.dispatch(
            hidden, w1, w2, ids.clone(), s1, s2, probabilities, mask,
            group, rows * world * TOP_K, 10.0,
        )
        return torch.where(mask.unsqueeze(1), output, 0), counts

    def validate(output, counts, reference):
        actual = output.cpu().float()
        assert counts.cpu().tolist() == reference_counts
        assert torch.count_nonzero(actual[:, 1:]).item() == 0
        assert torch.count_nonzero(actual[~active_host]).item() == 0
        torch.testing.assert_close(actual[:, 0], reference, rtol=0.03, atol=0.03125)
        return (actual[:, 0] - reference).abs().max().item()

    expected = input_at(0)
    dist.barrier()
    eager_error = validate(*dispatch(), expected)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        dispatch()
    stream.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output, counts = dispatch()
    torch.npu.current_stream().wait_stream(stream)
    graph_errors = []
    for offset in (1, 2, 3, 4):
        expected = input_at(offset)
        graph.replay()
        torch.npu.synchronize()
        graph_errors.append(validate(output, counts, expected))
    return {"rank": rank, "world": world, "rows": rows, "active_rows": int(active_host.sum()),
            "received_counts_match": True, "eager_max_abs": eager_error, "graph_max_abs": graph_errors}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bridge", type=Path)
    cli.add_argument("--nz", action="store_true")
    args = cli.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("hccl")
    world = dist.get_world_size()
    assert world == 4
    device = torch.device("npu", rank)
    dist.barrier()
    group = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
    torch.ops.load_library(str(args.bridge.resolve(strict=True)))
    torch.ops.task18_xllm_fused_ep.prepare()
    with torch.inference_mode():
        payload = weights(rank, device, args.nz)
        for rows in (5, 20):
            result = evaluate(rank, world, device, group, rows, payload)
            print(json.dumps({**result, "weight_layout": "NZ" if args.nz else "ND"}), flush=True)
    dist.destroy_process_group()
