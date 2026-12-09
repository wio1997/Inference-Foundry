"""Validate a proven one-DP receive ceiling using the retained CANN FuseEP binding."""

import argparse
from collections import Counter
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

from probe_fuseep_ep16_epilogue import HIDDEN, LOCAL_EXPERTS, device_weights
from probe_fuseep_owner_counts_ep16 import load

EP = 16
DP_SENDERS = 4
LOCAL_ROWS = 2048
EXPERTS = 400
TOPK = 6
BOUND = DP_SENDERS * LOCAL_ROWS * TOPK


def source_ids(sender, case):
    if sender >= DP_SENDERS:
        return torch.zeros((1, TOPK), dtype=torch.int32), torch.zeros(1, dtype=torch.bool)
    tokens = torch.arange(LOCAL_ROWS, dtype=torch.int32)[:, None]
    k = torch.arange(TOPK, dtype=torch.int32)[None, :]
    modulo = LOCAL_EXPERTS if case == "single_owner" else EXPERTS
    ids = (tokens * 13 + k * 3 + sender * 17) % modulo
    return ids, torch.ones(LOCAL_ROWS, dtype=torch.bool)


def compare(module, weights, rank, device, comm, case):
    ids_cpu, mask_cpu = source_ids(rank, case)
    ids, mask = ids_cpu.to(device), mask_cpu.to(device)
    probs = torch.full(ids.shape, 1 / TOPK, dtype=torch.float32, device=device)
    probs.mul_(mask[:, None])
    x = torch.full((ids.shape[0], HIDDEN), (rank + 1) / 16, dtype=torch.bfloat16, device=device)
    outputs = [torch.empty_like(x), torch.empty_like(x)]
    counts = [torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device) for _ in outputs]
    w1, w2, s1, s2 = weights
    expected = Counter(
        expert for sender in range(DP_SENDERS) for expert in source_ids(sender, case)[0].view(-1).tolist()
    )
    wanted = [expected[rank * LOCAL_EXPERTS + i] for i in range(LOCAL_EXPERTS)]
    actually_received = sum(wanted)
    if case == "single_owner" and rank == 0 and actually_received != BOUND:
        raise AssertionError("The fixture did not fill the proven upper bound")

    def dispatch(arm, *, capacity_probe=True):
        limit = (module._exact_owner_capacity(ids, mask, dist.group.WORLD, BOUND, dist)
                 if arm == 0 and capacity_probe else BOUND)
        torch.ops.sglang_dsv41_fused.dispatch(
            x, w1, w2, ids, s1, s2, probs, comm, limit, 10.0, EP, mask, outputs[arm], counts[arm],
        )
        return limit

    times = {"capacity_exact": [], "capacity_bound": []}
    peaks = {}
    exact = None
    for arm, name in ((0, "capacity_exact"), (1, "capacity_bound")):
        dist.barrier()
        exact_or_bound = dispatch(arm)
        torch.npu.synchronize()
        if counts[arm].cpu().tolist() != wanted or not torch.isfinite(outputs[arm]).all().item():
            raise ValueError(f"{name} expert counts or numerical validity changed")
        if not bool(mask.any()) and bool(outputs[arm].any()):
            raise ValueError(f"{name} produced an output for the inactive sender")
        if arm == 0:
            exact = exact_or_bound
    torch.testing.assert_close(outputs[0].float(), outputs[1].float(), rtol=0.045, atol=0.04)
    bitwise = torch.equal(outputs[0], outputs[1])
    for arm in (0, 1, 1, 0):
        name = ("capacity_exact", "capacity_bound")[arm]
        dist.barrier()
        torch.npu.synchronize()
        # Include the current reference's count reduction and scalar read.
        begin = perf_counter_ns()
        for _ in range(5):
            dispatch(arm)
            torch.npu.synchronize()
        times[name].append((perf_counter_ns() - begin) / 5_000_000)
        torch.npu.reset_peak_memory_stats()
        allocated = torch.npu.memory_allocated()
        torch.npu.synchronize()
        dispatch(arm)
        torch.npu.synchronize()
        peaks[name] = max(peaks.get(name, 0), torch.npu.max_memory_allocated() - allocated)
    return {"case": case, "local_rows": int(ids.shape[0]), "active_rows": int(mask_cpu.sum().item()),
            "received_rows": actually_received, "maximum_exact_capacity": exact,
            "safe_capacity": BOUND, "exact_expert_counts": True, "bitwise_output_equal": bitwise,
            "synchronized_end_to_end_call_ms": {name: median(arm) for name, arm in times.items()},
            "torch_peak_increment_bytes": peaks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrapper", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if torch.npu.device_count() != EP or int(os.environ["WORLD_SIZE"]) != EP:
        raise ValueError("The test requires the 16 logical endpoints of one 910C")
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        ready = torch.ones(1, device=device, dtype=torch.int32)
        dist.all_reduce(ready)
        if ready.item() != EP:
            raise ValueError("EP group initialization failed")
        comm = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        module = load(args.wrapper)
        module._load_binding()
        with torch.inference_mode():
            weights = device_weights(rank, device)
            cases = [compare(module, weights, rank, device, comm, mode)
                     for mode in ("spread", "single_owner")]
        dest = args.output / f"rank-{rank:02d}.json"
        tmp = dest.with_suffix(".json.next")
        tmp.write_text(json.dumps({"rank": rank, "cases": cases,
                                   "wrapper_sha256": sha256(args.wrapper.read_bytes()).hexdigest()}, indent=2) + "\n")
        tmp.replace(dest)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
