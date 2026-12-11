"""Measure a full EP16 FuseEP call versus split calls with at most 2048 rows."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu


EP = 16
FANOUT = 6
HIDDEN = 5120
INTERMEDIATE = 2304
LOCAL_EXPERTS = 25
EXPERTS = EP * LOCAL_EXPERTS
CAP = 196608
CASES = ((2048, 16, "balanced"), (3072, 16, "balanced"),
         (3072, 8, "skew"), (3072, 4, "skew"),
         (4096, 16, "balanced"), (4096, 8, "skew"))
TRIALS = 8


def weights(sender, device):
    """Synthetic nonuniform W8A8 weights in the production format."""
    offset = (torch.arange(LOCAL_EXPERTS, device=device) + sender * LOCAL_EXPERTS) % 13 + 1
    w1 = torch.ones((LOCAL_EXPERTS, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    w1[:, :4, :4] = offset.to(torch.int8)[:, None, None]
    w1[:, :4, INTERMEDIATE:INTERMEDIATE + 4] = 3
    w2 = torch.full((LOCAL_EXPERTS, INTERMEDIATE, HIDDEN), 2, dtype=torch.int8, device=device)
    w2[:, :4, :4] = (1 + offset % 5).to(torch.int8)[:, None, None]
    s1 = torch.full((LOCAL_EXPERTS, 2 * INTERMEDIATE), 0.00390625, dtype=torch.float32, device=device)
    s2 = torch.full((LOCAL_EXPERTS, HIDDEN), 0.00390625, dtype=torch.float32, device=device)
    return ([torch_npu.npu_format_cast(w1, 29)], [torch_npu.npu_format_cast(w2, 29)],
            [s1.view(torch.int32).to(torch.int64).flatten()], [s2.view(torch.int32).to(torch.int64).flatten()])


def route(sender, rows, active_senders, distribution):
    if sender >= active_senders:
        return torch.empty((0, FANOUT), dtype=torch.int32)
    token = torch.arange(rows, dtype=torch.int32)[:, None]
    slot = torch.arange(FANOUT, dtype=torch.int32)[None, :]
    ids = (token * 13 + slot * 3 + sender * 17) % EXPERTS
    if distribution == "skew":
        # A hot expert owner receives four routes per active row.
        ids[:, :4] %= LOCAL_EXPERTS
    return ids


def exact_distribution(routes, begin, end):
    flattened = torch.cat([ids[begin:end].flatten() for ids in routes]).to(torch.int64)
    histogram = torch.bincount(flattened, minlength=EXPERTS).view(EP, LOCAL_EXPERTS)
    capacity = int(histogram.sum(1).max())
    if not 0 < capacity <= CAP:
        raise ValueError(f"Fixture routed capacity {capacity} exceeds selected engine cap {CAP}")
    return histogram, capacity


def invoke(device, rank, comm, tensors, rows, active_senders, distribution):
    routes = [route(sender, rows, active_senders, distribution) for sender in range(EP)]
    live = rank < active_senders
    total, capacity = exact_distribution(routes, 0, rows)
    widths = [(0, rows, capacity)]
    if rows > 2048:
        first = exact_distribution(routes, 0, 2048)
        second = exact_distribution(routes, 2048, rows)
        assert torch.equal(first[0] + second[0], total)
        widths.extend(((0, 2048, first[1]), (2048, rows, second[1])))
    count = rows if live else 1
    expected_counts = total[rank].tolist()
    x = torch.empty((count, HIDDEN), dtype=torch.bfloat16, device=device)
    token = torch.arange(count, dtype=torch.int32, device=device)[:, None]
    col = torch.arange(HIDDEN, dtype=torch.int32, device=device)[None, :]
    x.copy_(((token * 3 + col * (rank + 7)) % 31 - 15).to(torch.bfloat16) / 16)
    ids = routes[rank].to(device) if live else torch.zeros((1, FANOUT), dtype=torch.int32, device=device)
    probs = torch.arange(1, FANOUT + 1, dtype=torch.float32, device=device).repeat(count, 1) / 21
    active = torch.full((count,), live, dtype=torch.bool, device=device)
    probs.mul_(active[:, None])
    out_full, out_split = (torch.zeros_like(x) for _ in range(2))
    count_full, count_split, count_one = (torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device)
                                           for _ in range(3))
    w1, w2, s1, s2 = tensors

    def dispatch(begin, end, limit, output, observed):
        part = slice(begin, end) if live else slice(0, 1)
        torch.ops.sglang_dsv41_fused.dispatch(
            x[part], w1, w2, ids[part], s1, s2, probs[part], comm, limit, 10.0, EP, active[part],
            output[part], observed,
        )

    def full():
        dispatch(*widths[0], out_full, count_full)

    def split():
        count_split.zero_()
        for part in widths[1:]:
            dispatch(*part, out_split, count_one)
            count_split.add_(count_one)

    ops = {"unsplit": (full, out_full, count_full)}
    if len(widths) > 1:
        ops["split"] = (split, out_split, count_split)
    measurements = {}
    for name, (run, output, counts) in ops.items():
        dist.barrier()
        run()
        torch.npu.synchronize()
        assert counts.cpu().tolist() == expected_counts
        assert bool(torch.isfinite(output).all()) and bool(output.any()) == live
        torch.npu.reset_peak_memory_stats()
        previous = torch.npu.memory_allocated()
        run()
        torch.npu.synchronize()
        measurements[name] = {"torch_peak_increment_bytes": torch.npu.max_memory_allocated() - previous,
                              "samples": []}
    if "split" in ops:
        bits = torch.equal(out_full.contiguous().view(torch.int16), out_split.contiguous().view(torch.int16))
        difference = (out_full.float() - out_split.float()).abs()
        parity = {"storage_bits_equal": bits, "max_abs": float(difference.max()),
                  "different_values": int(torch.count_nonzero(difference))}
    else:
        parity = None
    for trial in range(TRIALS):
        names = list(ops)
        if trial % 2:
            names.reverse()
        for name in names:
            dist.barrier()
            torch.npu.synchronize()
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            cpu_start = perf_counter_ns()
            begin.record()
            ops[name][0]()
            end.record()
            end.synchronize()
            measurements[name]["samples"].append({"device_ms": begin.elapsed_time(end),
                                                    "synchronized_host_ms": (perf_counter_ns() - cpu_start) / 1e6})
    return {"rows": rows, "active_senders": active_senders, "distribution": distribution,
            "rank_has_inputs": live, "received_routes": sum(expected_counts), "exact_expert_counts": True,
            "capacity_unsplit": capacity, "capacity_by_split": [entry[2] for entry in widths[1:]],
            "parity_unsplit_vs_split": parity, "arms": measurements}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binding", "provider", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--case", type=int, choices=range(len(CASES)), required=True)
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == EP and torch.npu.device_count() == EP
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    torch.ops.load_library(str(a.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == a.provider.resolve()
    dist.init_process_group("hccl", timeout=timedelta(seconds=140))
    try:
        comm = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        with torch.inference_mode():
            result = invoke(device, rank, comm, weights(rank, device), *CASES[a.case])
        tag = f"case-{a.case}-rank-{rank:02d}.json"
        record = {"rank": rank, "binding_sha256": sha256(a.binding.read_bytes()).hexdigest(),
                  "provider_sha256": sha256(a.provider.read_bytes()).hexdigest(),
                  "torch_npu": torch_npu.__version__, **result}
        pending = (a.output / tag).with_suffix(".json.next")
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(a.output / tag)
        dist.barrier()
    finally:
        dist.destroy_process_group()
