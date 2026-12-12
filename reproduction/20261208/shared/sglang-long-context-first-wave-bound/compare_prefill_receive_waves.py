"""Compare exact owner readback with fixed, provably bounded receive waves."""

from collections import Counter
from statistics import median
from time import monotonic_ns

import torch
import torch.distributed as dist
import torch_npu

from probe_fuseep_placement_numerics import HIDDEN, PROBE_CHANNELS, SLOTS, packed_weights
from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD


ROWS = 2048
GLOBAL_LIMIT = ROWS * TOP_K * WORLD
WAVES = (2, 4)
RTOL = 0.045
ATOL = 0.04


def compare(case, rank, comm_name, device, restore):
    placement = case["logical_placement_before"]
    records = case["ranks"]
    assert case["batch_tokens"] == [8192] * 4 and len(records) == WORLD
    assert all(row["active_rows"] == row["source_rows"] == ROWS for row in records)
    routes = [restore(row["histogram"], placement, ROWS)[1] for row in records]
    hist = Counter(slot for sender in routes for token in sender for slot in token)
    expected = [hist[slot] for slot in range(rank * SLOTS, (rank + 1) * SLOTS)]
    largest = max(sum(hist[slot] for slot in range(start, start + SLOTS))
                  for start in range(0, EXPERTS, SLOTS))
    weight13, weight2, scale13, scale2 = packed_weights(placement, rank, device)
    ids = torch.tensor(routes[rank], dtype=torch.int32, device=device)
    ids_long = ids.flatten().long()
    signal = torch.zeros((ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
    rows = torch.arange(ROWS, dtype=torch.int32).reshape(-1, 1)
    channels = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, -1)
    signal[:, :PROBE_CHANNELS] = (((rows * 27 + channels * 11 + rank * 31 + rows * channels) % 127 - 63) / 64
                                  ).to(device=device, dtype=torch.bfloat16)
    weight = ((rows * 3 + torch.arange(TOP_K).reshape(1, -1) * 7 + rank) % 15 + 1).float()
    probabilities = (weight / weight.sum(dim=-1, keepdim=True)).to(device)
    active = torch.ones(ROWS, dtype=torch.bool, device=device)
    votes = active.unsqueeze(-1).expand_as(ids).reshape(-1).to(torch.int32)
    output = torch.zeros_like(signal)
    counts = tuple(torch.empty(SLOTS, dtype=torch.int32, device=device) for _ in range(max(WAVES)))

    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_buffer_size": 16, "group_name": "task18_receive_wave_histogram"}
    histogram_group = dist.new_group(ranks=list(range(WORLD)), backend="hccl", pg_options=options)

    def dispatch(start, end, capacity, count):
        torch.ops.sglang_dsv41_fused.dispatch(
            signal[start:end], weight13, weight2, ids[start:end], scale13, scale2,
            probabilities[start:end], comm_name, capacity, 10.0, WORLD, active[start:end],
            output[start:end], count,
        )

    def exact():
        histogram = torch.zeros(EXPERTS, dtype=torch.int32, device=device)
        histogram.scatter_add_(0, ids_long, votes)
        dist.all_reduce(histogram, op=dist.ReduceOp.SUM, group=histogram_group)
        capacity = max(1, int(histogram.reshape(WORLD, SLOTS).sum(dim=1).max().item()))
        assert capacity == largest
        dispatch(0, ROWS, capacity, counts[0])
        return counts[0]

    def bounded(number):
        assert ROWS % number == 0
        per_wave = ROWS // number
        # Even if every route in the wave chooses a single receiving rank,
        # that rank cannot receive more than these ROWS * EP * top-k values.
        capacity = per_wave * WORLD * TOP_K
        assert capacity <= GLOBAL_LIMIT
        for wave in range(number):
            start = wave * per_wave
            dispatch(start, start + per_wave, capacity, counts[wave])
        return torch.stack(counts[:number]).sum(dim=0, dtype=torch.int32)

    arms = (("exact", exact), ("two_waves", lambda: bounded(2)), ("four_waves", lambda: bounded(4)))
    dist.barrier()
    expected_counts = exact().cpu().tolist()
    assert expected_counts == expected
    baseline = output.cpu().float()
    checks = {}
    for name, invoke in arms[1:]:
        dist.barrier()
        received = invoke().cpu().tolist()
        observed = output.cpu().float()
        checks[name] = {"counts_exact": received == expected,
                        "max_absolute_error": float((observed - baseline).abs().max()),
                        "outside_tolerance": int((~torch.isclose(observed, baseline, rtol=RTOL, atol=ATOL)).sum())}
    timing = {name: {"stream_ms": [], "synchronized_wall_ms": [], "torch_peak_increment_bytes": []}
              for name, _ in arms}
    for sample in range(12):
        order = arms[sample % len(arms):] + arms[:sample % len(arms)]
        for name, invoke in order:
            before = torch.npu.Event(enable_timing=True)
            after = torch.npu.Event(enable_timing=True)
            dist.barrier()
            torch.npu.synchronize()
            start_memory = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            start = monotonic_ns()
            before.record()
            invoke()
            after.record()
            after.synchronize()
            end = monotonic_ns()
            if sample >= len(arms):
                entry = timing[name]
                entry["stream_ms"].append(before.elapsed_time(after))
                entry["synchronized_wall_ms"].append((end - start) / 1e6)
                entry["torch_peak_increment_bytes"].append(torch.npu.max_memory_allocated() - start_memory)
    dist.barrier()
    dist.destroy_process_group(histogram_group)
    return {"rank": rank, "source_rows": ROWS, "exact_capacity": largest,
            "received_routes": sum(expected), "bounded_capacities": [GLOBAL_LIMIT // waves for waves in WAVES],
            "checks": checks, "tolerance": {"rtol": RTOL, "atol": ATOL},
            "arms": timing, "wall_medians_ms": {name: median(row["synchronized_wall_ms"]) for name, row in timing.items()}}
