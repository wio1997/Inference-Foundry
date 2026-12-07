"""Partition measured graph device activity without adding overlapping kernel times."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


def kernel_group(name):
    lower = name.lower()
    if lower == "dispatchffncombine":
        return "fused_moe"
    if any(key in lower for key in ("hccl", "hcom", "allreduce", "allgather", "reducescatter", "alltoall")):
        return "separate_collectives"
    if any(key in lower for key in ("flashmla", "lightningindex", "flashattention")):
        return "attention_and_index"
    if "matmul" in lower or "gemm" in lower:
        return "matrix_products"
    return "other_device_activity"


def coverage(rows):
    events = []
    calls = Counter()
    for row in rows:
        start = Decimal(row["Start Time(us)"].strip())
        elapsed = Decimal(row["Duration(us)"].strip())
        if elapsed <= 0:
            raise ValueError("Non-positive duration in the verified graph")
        group = kernel_group(row["Name"])
        calls[group] += 1
        events.extend(((start, group, 1), (start + elapsed, group, -1)))
    active = Counter()
    inclusive = Counter()
    exclusive = Counter()
    overlap = 0
    events.sort()
    previous = events[0][0]
    for instant, group, delta in events:
        milliseconds = (instant - previous) / 1000
        if active:
            for running in active:
                inclusive[running] += milliseconds
            if len(active) == 1:
                exclusive[next(iter(active))] += milliseconds
            else:
                overlap += milliseconds
        active[group] += delta
        if not active[group]:
            del active[group]
        previous = instant
    if active:
        raise ValueError("Unmatched graph activity")
    return {
        "kernel_calls": dict(calls),
        "inclusive_ms": {k: float(v) for k, v in inclusive.items()},
        "exclusive_ms": {k: float(v) for k, v in exclusive.items()},
        "multiple_groups_overlap_ms": float(overlap),
        "all_active_union_ms": float(sum(exclusive.values()) + overlap),
    }


def analyze(joined_path, kernel_path):
    joined_raw = joined_path.read_bytes()
    joined = json.loads(joined_raw)
    kernel_sha = sha256(kernel_path.read_bytes()).hexdigest()
    if kernel_sha != joined["kernel_table_sha256"]:
        raise ValueError("Kernel table differs from the verified Model ID binding")
    with kernel_path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["Device_id"] == str(joined["rank"])]
    observed = []
    for launch in joined["raw_graphs"]:
        selected = [row for row in rows if row["Model ID"] == str(launch["model_id"])]
        if len(selected) != launch["kernel_count"]:
            raise ValueError("Kernel count differs from the verified replay")
        result = coverage(selected)
        if abs(result["all_active_union_ms"] - launch["union_ms"]) > 0.00001:
            raise ValueError("Graph device activity does not reproduce the original union")
        observed.append({"model_id": launch["model_id"], **result})
    return {
        "scope": "One real pure decode scheduler member, using uniquely bound graph replays. "
                 "The fused MoE operator can include internal compute and communication.",
        "rank": joined["rank"],
        "request_step": joined["request_step"],
        "native_step": joined["native_step"],
        "joined_graph_sha256": sha256(joined_raw).hexdigest(),
        "kernel_table_sha256": kernel_sha,
        "graphs": observed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joined", type=Path)
    parser.add_argument("kernels", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.joined, args.kernels), indent=2))
