"""Compare one validation collective per FuseEP batch with validation per layer."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu

from probe_fuseep_bounded_prefill import EP, EXPERTS, TOPK
from probe_fuseep_ep16_epilogue import HIDDEN, LOCAL_EXPERTS, device_weights
from probe_fuseep_owner_counts_ep16 import load

LAYERS = 4
DP_CASES = ((8192, 8192, 8192, 8192),)
WAVE_ROWS = 1024


def source_ids(rank, mode, dp_rows):
    dp = rank // 4
    active_rows = min(2048, dp_rows[dp])
    rows = torch.arange(max(1, active_rows), dtype=torch.int32)
    experts = torch.arange(TOPK, dtype=torch.int32)
    modulus = LOCAL_EXPERTS if mode == "single_owner" else EXPERTS
    ids = (13 * rows[:,None] + 3 * experts[None,:] + 17 * rank) % modulus
    active = rows < active_rows
    ids.masked_fill_(~active[:, None], 0)
    return ids, active


def evaluate(module, rank, device, group, comm, weights, mode, dp_rows):
    limit = module.prefill_receive_limit(dp_rows, True)
    expected = 98304 if dp_rows[2]==0 else 196608
    if limit != expected:
        raise ValueError(f"Unexpected multi-Prefill receive ceiling: {limit}, wanted {expected}")
    ids_cpu, active_cpu = source_ids(rank, mode, dp_rows)
    ids, active = ids_cpu.to(device), active_cpu.to(device)
    probs = active[:, None].to(torch.float32).expand_as(ids).contiguous() / ids.shape[1]
    x = torch.full((len(ids), HIDDEN), (rank + 1) / 16, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)
    counts = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    w1, w2, s1, s2 = weights

    wave_counts = torch.empty_like(counts)
    # There are 16 full sender ranks. Sum every top-k slot conservatively.
    wave_limit = EP * WAVE_ROWS * TOPK

    def invoke(inputs, route_ids, route_probs, mask, capacity, output, found):
        torch.ops.sglang_dsv41_fused.dispatch(
            inputs, w1, w2, route_ids, s1, s2, route_probs, comm, capacity, 10.0, EP, mask, output, found,
        )

    def forward(batched, *, faults=False):
        state = module.PrefillRouteCheck(dp_rows, rank // 4, device) if batched else None
        for layer in range(LAYERS):
            current_ids, current_mask = ids.clone(), active.clone()
            if faults:
                if rank == 0 and layer == 0:
                    current_ids[0,:2] = torch.tensor([-1, EXPERTS], dtype=torch.int32, device=device)
                if dp_rows[3] == 0 and rank == 12 and layer == 2:
                    current_mask[0] = True
            if state is None:
                cap = module._exact_owner_capacity(current_ids, current_mask, group, limit, dist)
                invoke(x, current_ids, probs, current_mask, cap, out, counts)
            else:
                route_probs = state.safe_inputs(current_ids, probs, current_mask, EXPERTS)
                counts.zero_()
                for offset in (0, WAVE_ROWS):
                    part = slice(offset, offset + WAVE_ROWS)
                    invoke(x[part], current_ids[part], route_probs[part], current_mask[part],
                           wave_limit, out[part], wave_counts)
                    counts.add_(wave_counts)
        if state is not None:
            state.check(group, dist)

    forward(False)
    torch.npu.synchronize()
    old_output, old_counts = out.clone(), counts.clone()
    forward(True)
    torch.npu.synchronize()
    if (not torch.equal(old_output, out) or not torch.equal(old_counts, counts)
            or not torch.isfinite(out).all().item()):
        raise ValueError("Batch validation changed the output or counts on valid input")

    if mode == "spread":
        try:
            forward(True, faults=True)
        except ValueError as exc:
            padded = 1 if dp_rows[3] == 0 else 0
            if str(exc) != ("FuseEP Prefill batch has 2 invalid active expert routes "
                            f"and {padded} active rows beyond their padded DP source limits"):
                raise
        else:
            raise ValueError("The batch guard failed to detect malformed routing")

    timing = {0: [], 1: []}
    for arm in (0, 1, 1, 0):
        dist.barrier()
        torch.npu.synchronize()
        begin = perf_counter_ns()
        for _ in range(4):
            forward(arm)
        torch.npu.synchronize()
        timing[arm].append((perf_counter_ns() - begin) / 4_000_000)
    peaks = {}
    for arm in (0, 1):
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        resident = torch.npu.memory_allocated()
        forward(arm)
        torch.npu.synchronize()
        peaks["per_layer" if arm==0 else "per_batch"] = torch.npu.max_memory_allocated() - resident
    return {
        "distribution": mode, "layers_per_batch": LAYERS, "dp_rows": dp_rows,
        "torch_peak_delta_bytes": peaks,
        "local_rows": len(ids_cpu), "local_active_rows": int(active_cpu.sum()),
        "control_limit": limit, "wave_limit": wave_limit, "waves": 2,
        "same_counts": True, "bitwise_outputs": True,
        "faults_rejected": mode == "spread",
        "reference_batch_ms": median(timing[0]), "candidate_batch_ms": median(timing[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrapper", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        world = dist.group.WORLD
        if world.size() != EP:
            raise ValueError("Expected the 16 logical devices of one 910C")
        warm = torch.ones(1, device=device, dtype=torch.int32)
        dist.all_reduce(warm)
        if warm.item() != EP:
            raise ValueError("EP communicator initialization failed")
        comm = world._get_backend(device).get_hccl_comm_name(rank)
        module = load(args.wrapper)
        module._load_binding()
        with torch.inference_mode():
            weights = device_weights(rank, device)
            cases = [evaluate(module, rank, device, world, comm, weights, dist_case, dp)
                     for dp in DP_CASES for dist_case in ("spread", "single_owner")]
        dest = args.output / f"rank-{rank:02d}.json"
        tmp = dest.with_suffix(".json.next")
        tmp.write_text(json.dumps({"rank":rank, "cases":cases,
                                   "wrapper_sha256":sha256(args.wrapper.read_bytes()).hexdigest()})+"\n")
        tmp.replace(dest)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
