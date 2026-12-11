"""Compare identical EP16 dispatch work with group-wide and rank-local bounds."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch_npu  # Registers the Ascend Torch backend.

from probe_fuseep_placement_numerics import HIDDEN, PROBE_CHANNELS, packed_weights
from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD, restore_histogram


ROWS = 2048
SLOTS = EXPERTS // WORLD
ORDER = ("common", "local", "local", "common", "local", "common", "common", "local")


def read_fixture(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    records = sorted(data["ranks"], key=lambda row: row["rank"])
    if (data["batch_tokens"] != [8192] * 4 or [row["rank"] for row in records] != list(range(WORLD))
            or any(row["source_rows"] != ROWS or row["active_rows"] != ROWS for row in records)):
        raise ValueError("Expected the observed fully active Prefill geometry")
    counts = Counter()
    for row in records:
        counts.update(dict(row["histogram"]))
    received = [sum(counts[i] for i in range(rank * SLOTS, (rank + 1) * SLOTS)) for rank in range(WORLD)]
    if sum(received) != WORLD * ROWS * TOP_K or max(received) != max(row["capacity"] for row in records):
        raise ValueError("Input distribution and the observed global receive extent do not agree")
    return data, records, counts, received, sha256(raw).hexdigest()


def run_one(path, rank, device, name):
    data, records, counts, received, fixture_sha = read_fixture(path)
    indices = torch.tensor(restore_histogram(records[rank]["histogram"], ROWS), dtype=torch.int32, device=device)
    source_rows = torch.arange(ROWS, dtype=torch.int32).reshape(-1, 1)
    channels = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, -1)
    features = ((source_rows * 27 + channels * 11 + rank * 31 + source_rows * channels) % 127 - 63).float() / 64
    hidden = torch.zeros((ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
    hidden[:, :PROBE_CHANNELS] = features.to(device=device, dtype=torch.bfloat16)
    k = torch.arange(TOP_K, dtype=torch.int32).reshape(1, -1)
    scores = ((source_rows * 3 + k * 7 + rank) % 15 + 1).float()
    scores = (scores / scores.sum(dim=-1, keepdim=True)).to(device)
    active = torch.ones(ROWS, dtype=torch.bool, device=device)
    w13, w2, s13, s2 = packed_weights(data["logical_placement_before"], rank, device)
    outputs = {mode: torch.zeros_like(hidden) for mode in ("common", "local")}
    counters = {mode: torch.zeros(SLOTS, dtype=torch.int32, device=device) for mode in outputs}
    expected = [counts[x] for x in range(rank * SLOTS, (rank + 1) * SLOTS)]
    limits = {"common": max(received), "local": max(1, received[rank])}
    event_ms = {mode: [] for mode in outputs}
    peaks = {mode: [] for mode in outputs}

    def dispatch(mode):
        outputs[mode].zero_()
        counters[mode].zero_()
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        baseline = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        begin.record()
        torch.ops.sglang_dsv41_fused.dispatch(
            hidden, w13, w2, indices, s13, s2, scores, name, limits[mode], 10.0, WORLD, active,
            outputs[mode], counters[mode],
        )
        end.record()
        end.synchronize()
        return {"ms": begin.elapsed_time(end), "peak_growth_bytes": torch.npu.max_memory_allocated() - baseline}

    for mode in ("common", "local"):
        dispatch(mode)
        if counters[mode].cpu().tolist() != expected or not outputs[mode].count_nonzero().item():
            raise RuntimeError(f"Invalid {mode} output on rank {rank}, layer {data['layer']}")
    if not torch.equal(outputs["common"], outputs["local"]):
        raise RuntimeError(f"Rank-local limit changes BF16 output on rank {rank}, layer {data['layer']}")
    digest = sha256(outputs["common"].cpu().view(torch.int16).numpy().tobytes()).hexdigest()
    for mode in ORDER:
        row = dispatch(mode)
        event_ms[mode].append(row["ms"])
        peaks[mode].append(row["peak_growth_bytes"])
        if counters[mode].cpu().tolist() != expected or not torch.equal(outputs["common"], outputs["local"]):
            raise RuntimeError(f"Rank-local limit is not repeatable on rank {rank}, layer {data['layer']}")
    return {"layer": data["layer"], "rank": rank, "fixture_sha256": fixture_sha, "limits": limits,
            "received_count": received[rank], "observed_counts_match": True, "output_bitwise_match": True,
            "output_sha256": digest, "device_ms": event_ms, "allocated_peak_growth_bytes": peaks}


def main(binding, provider, output, *inputs):
    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    os.environ["SGLANG_DSV41_FUSED_MOE_OPAPI"] = provider
    torch.ops.load_library(binding)
    if Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() != Path(provider).resolve():
        raise RuntimeError("Dispatch is not bound to the supplied operator provider")
    dist.init_process_group("hccl")
    try:
        name = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        for path in map(Path, inputs):
            result = run_one(path, rank, device, name)
            dest = Path(output) / f"layer-{result['layer']:02d}-rank-{rank:02d}.json"
            dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(*sys.argv[1:])
