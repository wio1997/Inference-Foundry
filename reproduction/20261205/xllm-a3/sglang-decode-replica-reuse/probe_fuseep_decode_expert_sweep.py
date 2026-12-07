"""Compare local and remote routing for the same five-row W8A8 MoE dispatch."""

from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path
import json
import os
from statistics import median

import torch
import torch.distributed as dist
import torch_npu


E = 25
K = 6
M = 5
H = 5120
I = 2304
CAPACITIES = (120, 1920)


def inputs(rank, world, device):
    # Expert indices have identical per-rank receive counts in both routes.
    local_ids = (torch.arange(M, device=device)[:, None] * 7 + torch.arange(K, device=device)[None, :] * 3) % E
    peer_shift = 1 + torch.arange(K, device=device) % (world - 1)
    routes = [
        (local_ids + rank * E).to(torch.int32),
        (local_ids + ((rank + peer_shift) % world) * E).to(torch.int32),
    ]
    expected = torch.bincount(local_ids.flatten(), minlength=E).to(torch.int32)
    x = torch.zeros((M, H), dtype=torch.bfloat16, device=device)
    x[:, :4] = torch.tensor([1.0, -0.5, 0.75, 2.0], device=device)
    x[:, :1] *= 1 + (rank + torch.arange(M, device=device)[:, None] % 5) / 4
    probs = torch.full((M, K), 1 / K, dtype=torch.float32, device=device)
    mask = torch.ones((M,), dtype=torch.bool, device=device)
    w1 = torch.zeros((E, H, 2 * I), dtype=torch.int8, device=device)
    w1[:, :4, :4] = 12
    w1[:, :4, I:I + 4] = 3
    w1 = torch_npu.npu_format_cast(w1, 29)
    w2 = torch.zeros((E, I, H), dtype=torch.int8, device=device)
    w2[:, :4, :4] = 2
    w2 = torch_npu.npu_format_cast(w2, 29)
    s1 = torch.full((E, 2 * I), 0.015625, dtype=torch.float32, device=device)
    s2 = torch.full((E, H), 0.03125, dtype=torch.float32, device=device)
    return x, routes, expected, probs, mask, [w1], [w2], [s1.view(torch.int32).to(torch.int64).flatten()], [
        s2.view(torch.int32).to(torch.int64).flatten()
    ]


def collect(rank, world, name, device, graph_mode):
    x, routes, counts_expected, probs, mask, w1, w2, s1, s2 = inputs(rank, world, device)
    expected_output = None
    arms = []
    for capacity in CAPACITIES:
        for route_name, route in zip(("local", "remote"), routes, strict=True):
            out = torch.zeros_like(x)
            counts = torch.empty((E,), device=device, dtype=torch.int32)

            def dispatch(out=out, counts=counts, route=route, capacity=capacity):
                torch.ops.sglang_dsv41_fused.dispatch(
                    x, w1, w2, route, s1, s2, probs, name, capacity, 10.0, world, mask, out, counts
                )

            for _ in range(3):
                dist.barrier()
                dispatch()
            torch.npu.synchronize()
            if not torch.equal(counts, counts_expected):
                raise AssertionError(f"{route_name} route yielded a different expert count")
            if expected_output is None:
                expected_output = out.clone()
                if not bool(torch.isfinite(expected_output).all()) or not bool(expected_output[:, :4].any()):
                    raise AssertionError("Expected finite nonzero output")
            if not torch.equal(out, expected_output):
                raise AssertionError(f"{route_name} route yielded a different output")

            if graph_mode:
                graph = torch.npu.NPUGraph()
                dist.barrier()
                with torch.npu.graph(graph):
                    dispatch()
                dist.barrier()
                graph.replay()
                torch.npu.synchronize()
                if not torch.equal(out, expected_output) or not torch.equal(counts, counts_expected):
                    raise AssertionError(f"{route_name} graph yielded a different output or route count")
                call = graph.replay
            else:
                call = dispatch
            key = f"{route_name}_{capacity}"
            arms.append((key, call, out, counts))

    return measure_arms(arms)


def measure_arms(arms):
    energies = {key: [] for key, *_ in arms}
    for repeat in range(16):
        for key, call, *_ in (arms if repeat % 2 == 0 else list(reversed(arms))):
            dist.barrier()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            call()
            end.record()
            end.synchronize()
            energies[key].append(start.elapsed_time(end))
    return {key: {"median_ms": median(times), "samples":len(times)} for key,times in energies.items()}


def collect_active_sweep(rank, world, name, device):
    x, routes, _, probs, _, w1, w2, s1, s2 = inputs(rank, world, device)
    arms = []
    active_indices = torch.arange(M, device=device)
    for active in (0, 1, M):
        mask = active_indices < active
        active_probs = probs * mask[:, None]
        ids = torch.where(mask[:, None], routes[1], 0)
        expected_counts = torch.bincount(routes[0][:active].flatten() % E, minlength=E).to(torch.int32)
        out = torch.zeros_like(x)
        counts = torch.empty((E,), device=device, dtype=torch.int32)

        def dispatch(out=out, counts=counts, ids=ids, active_probs=active_probs, mask=mask):
            torch.ops.sglang_dsv41_fused.dispatch(
                x, w1, w2, ids, s1, s2, active_probs, name, 120, 10.0, world, mask, out, counts
            )

        for _ in range(3):
            dist.barrier()
            dispatch()
        torch.npu.synchronize()
        assert torch.equal(counts, expected_counts)
        eager = out.clone()
        assert not bool(eager[active:].any())
        assert active == 0 or bool(eager[:active, :4].any())
        graph = torch.npu.NPUGraph()
        dist.barrier()
        with torch.npu.graph(graph):
            dispatch()
        dist.barrier()
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(out, eager) and torch.equal(counts, expected_counts)
        # An ACL graph stores pointers. Keep each arm's distinct input
        # tensors alive until the final replay has completed.
        arms.append((f"active_{active}", graph.replay, out, counts, (ids, active_probs, mask)))
        print(f"active={active} graph and output verified on rank {rank}", flush=True)
    return measure_arms(arms)


def collect_expert_sweep(rank, world, name, device):
    x, _, _, probs, mask, w1, w2, s1, s2 = inputs(rank, world, device)
    slots = torch.arange(K, device=device)[None, :]
    tokens = torch.arange(M, device=device)[:, None]
    peer = (rank + 1 + slots % (world - 1)) % world
    arms = []
    reference = None
    for pattern, local_ids in (
        ("compact", (3 * slots).expand(M, K)),
        ("spread", (7 * tokens + 3 * slots) % E),
    ):
        ids = (local_ids + peer * E).to(torch.int32)
        expected_counts = torch.bincount(local_ids.reshape(-1), minlength=E).to(torch.int32)
        assert int(expected_counts.sum()) == M * K
        out = torch.zeros_like(x)
        counts = torch.empty((E,), device=device, dtype=torch.int32)

        def dispatch(out=out, counts=counts, ids=ids):
            torch.ops.sglang_dsv41_fused.dispatch(
                x, w1, w2, ids, s1, s2, probs, name, 120, 10.0, world, mask, out, counts
            )

        for _ in range(3):
            dist.barrier()
            dispatch()
        torch.npu.synchronize()
        assert torch.equal(counts, expected_counts)
        if reference is None:
            reference = out.clone()
            assert bool(reference[:, :4].any()) and bool(torch.isfinite(reference).all())
        else:
            assert torch.equal(out, reference)
        graph = torch.npu.NPUGraph()
        dist.barrier()
        with torch.npu.graph(graph):
            dispatch()
        dist.barrier()
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(out, reference) and torch.equal(counts, expected_counts)
        arms.append((pattern, graph.replay, out, counts, ids))
        print(f"{pattern} active experts={int(expected_counts.count_nonzero())} rank={rank}", flush=True)
    return measure_arms(arms)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--active-sweep", action="store_true")
    parser.add_argument("--expert-sweep", action="store_true")
    args = parser.parse_args()
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 4, "This is the four-rank communication diagnostic"
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    torch.ops.load_library(str(args.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == args.provider.resolve()
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        name = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        if args.expert_sweep:
            stats = collect_expert_sweep(rank, world, name, device)
            mode = "expert_sweep_graph"
        elif args.active_sweep:
            stats = collect_active_sweep(rank, world, name, device)
            mode = "active_sweep_graph"
        else:
            stats = collect(rank, world, name, device, args.graph)
            mode = "graph" if args.graph else "eager"
        print(json.dumps({"rank": rank, "world": world, "mode": mode, "records": stats}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
