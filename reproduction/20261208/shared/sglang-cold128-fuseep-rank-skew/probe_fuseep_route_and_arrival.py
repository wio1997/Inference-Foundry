"""Isolate observed route imbalance from observed host arrival spread on EP16."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns, sleep

import torch
import torch.distributed as dist
import torch_npu

from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD, balanced_histogram, restore_histogram


SLOTS = EXPERTS // WORLD
HIDDEN = 5120
INTERMEDIATE = 2304
INCUMBENT_BINDING = "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18"
INCUMBENT_PROVIDER = "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea"


def pack_weights(device):
    w13 = torch.zeros((SLOTS, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    w2 = torch.zeros((SLOTS, INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    w13[:, :1, 0] = 1
    w13[:, :1, INTERMEDIATE] = 1
    w2[:, :1, 0] = 1
    w13 = torch_npu.npu_format_cast(w13, 29)
    w2 = torch_npu.npu_format_cast(w2, 29)
    assert all(torch_npu.get_npu_format(value) == 29 for value in (w13, w2))
    s13 = torch.full((SLOTS * 2 * INTERMEDIATE,), 0x3F800000, dtype=torch.int64, device=device)
    s2 = torch.full((SLOTS * HIDDEN,), 0x3F800000, dtype=torch.int64, device=device)
    return [w13], [w2], [s13], [s2]


def collect_histograms(records, mode):
    histograms = []
    summed = [0] * EXPERTS
    for rank, record in enumerate(records):
        assert record["rank"] == rank
        histogram = (balanced_histogram(rank, record["active_rows"])
                     if mode == "balanced" else record["candidate_histogram" if mode == "candidate" else "histogram"])
        histograms.append(histogram)
        for expert, count in histogram:
            summed[expert] += count
    return histograms, summed


def restore_with_placement(histogram, placement, active):
    logical = Counter()
    physical = defaultdict(deque)
    for slot, count in histogram:
        expert = placement[slot]
        logical[expert] += count
        physical[expert].extend([slot] * count)
    ids = restore_histogram(list(logical.items()), active)
    routed = [[physical[expert].popleft() for expert in row] for row in ids]
    assert all(not extra for extra in physical.values())
    assert [[placement[slot] for slot in row] for row in routed] == ids
    return ids, routed


def compare(case, rank, name, device, weights):
    records = case["ranks"]
    current = records[rank]
    rows, active = current["source_rows"], current["active_rows"]
    if rows < 1:
        raise ValueError("The paired device fixture requires the recorded positive sender shapes")
    incumbent, expected = collect_histograms(records, "recorded")
    placement_before = case.get("logical_placement_before")
    placement_after = case.get("logical_placement_after")
    alternative, other_expected = collect_histograms(records, "candidate" if placement_after else "balanced")
    if placement_after:
        before_ids, _ = restore_with_placement(incumbent[rank], placement_before, active)
        after_ids, _ = restore_with_placement(alternative[rank], placement_after, active)
        assert before_ids == after_ids
    lower = max(sum(hist[start:start + SLOTS])
                for hist in (other_expected, expected) for start in range(0, EXPERTS, SLOTS))
    capacity = max(lower, *(record["capacity"] for record in records))
    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    x[:active, 0] = 6
    mask = torch.arange(rows, device=device) < active
    probs = torch.zeros((rows, TOP_K), dtype=torch.float32, device=device)
    probs[:active] = 1 / TOP_K
    w13, w2, s13, s2 = weights

    def arm(hist, counts, placement=None):
        if placement is None:
            restored = restore_histogram(hist[rank], active)
        else:
            _, restored = restore_with_placement(hist[rank], placement, active)
        restored.extend([[0] * TOP_K for _ in range(rows - active)])
        ids = torch.tensor(restored, dtype=torch.int32, device=device)
        out = torch.zeros_like(x)
        observed = torch.empty((SLOTS,), device=device, dtype=torch.int32)

        def invoke():
            torch.ops.sglang_dsv41_fused.dispatch(
                x, w13, w2, ids, s13, s2, probs, name, capacity, 10.0, WORLD, mask, out, observed,
            )

        dist.barrier()
        invoke()
        torch.npu.synchronize()
        assert observed.cpu().tolist() == counts[rank * SLOTS:(rank + 1) * SLOTS]
        assert not torch.count_nonzero(out[:, 1:]).item()
        torch.testing.assert_close(out[:active, 0].float(), torch.full((active,), 35.9109856, device=device),
                                   rtol=0.02, atol=0.5)
        assert not torch.count_nonzero(out[active:]).item()
        return invoke, out

    other_call, other_out = arm(alternative, other_expected, placement_after)
    incumbent_call, incumbent_out = arm(incumbent, expected, placement_before)
    assert torch.equal(other_out, incumbent_out)
    if placement_after:
        arms = (("recorded_routes", incumbent_call, 0), ("deepinfer_local_swaps", other_call, 0))
    else:
        arms = (("balanced", other_call, 0), ("recorded_routes", incumbent_call, 0),
                ("recorded_routes_and_arrivals", incumbent_call, current["launch_offset_ns"]))
    result = {mode: [] for mode, _, _ in arms}
    for sample in range(12):
        sequence = arms[sample % len(arms):] + arms[:sample % len(arms)]
        for mode, invoke, delay in sequence:
            before = torch.npu.Event(enable_timing=True)
            after = torch.npu.Event(enable_timing=True)
            dist.barrier()
            torch.npu.synchronize()
            if delay:
                sleep(delay * 1e-9)
            before.record()
            launch = monotonic_ns()
            invoke()
            after.record()
            after.synchronize()
            result[mode].append({"launch_ns": launch, "stream_ms": before.elapsed_time(after)})
    return {"rank": rank, "source_rows": rows, "active_rows": active, "capacity": capacity, "arms": result}


def run(args):
    for path, expected in ((args.binding, INCUMBENT_BINDING), (args.provider, INCUMBENT_PROVIDER)):
        assert sha256(path.read_bytes()).hexdigest() == expected
    os.environ["SGLANG_DSV41_FUSED_MOE_OPAPI"] = str(args.provider.resolve())
    torch_npu.npu.config.allow_internal_format = True
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    torch.ops.load_library(str(args.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == args.provider.resolve()
    dist.init_process_group("hccl")
    assert dist.get_world_size() == WORLD
    name = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
    raw = args.fixture.read_bytes()
    case = json.loads(raw)
    if case.get("probe_kind") == "placement_numerics":
        from probe_fuseep_placement_numerics import compare as compare_numerics

        result = compare_numerics(case, rank, name, device, restore_with_placement)
    elif case.get("probe_kind") == "native_context_repeat":
        from probe_native_tail_moe_repeat import compare as compare_native

        result = compare_native(case, rank, name, device, restore_with_placement)
    else:
        result = compare(case, rank, name, device, pack_weights(device))
    result["fixture_sha256"] = sha256(raw).hexdigest()
    dist.barrier()
    dist.destroy_process_group()
    (args.output / f"rank-{rank:02}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture", "binding", "provider", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
