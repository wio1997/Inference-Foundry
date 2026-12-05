#!/usr/bin/env python3
"""Summarize verified Ascend device intervals for one SGLang Prefill chunk."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


HOST_PHASES = {
    "profiler.member",
    "profiler.raw_stop",
    "worker.forward_call",
    "scheduler.run_batch",
}


def interval_union(intervals):
    covered = 0
    prior_end = 0
    for start, end in sorted(intervals):
        covered += max(0, end - max(start, prior_end))
        prior_end = max(prior_end, end)
    return covered


def summarize(device_path, scheduler_path, step):
    device_raw = device_path.read_bytes()
    scheduler_raw = scheduler_path.read_bytes()
    rows = [json.loads(line) for line in device_raw.splitlines() if line]
    rank_scope, = {(row["rank"], row["step"], row["clock"]) for row in rows}
    rank, mapped_step, clock = rank_scope
    if mapped_step != step or rank % 4 or not clock:
        raise ValueError("Expected the specified Prefill chunk on the target attention-TP leader clock")
    groups = defaultdict(list)
    windows = []
    for row in rows:
        left, right = row["start_ns"], row["end_ns"]
        if row["phase"] != "device.activity" or not 0 <= left < right:
            raise ValueError("Expected a positive mapped device activity interval")
        groups[row["name"]].append((left, right))
        windows.append((left, right))

    host = {}
    for row in (json.loads(line) for line in scheduler_raw.splitlines() if line):
        if row.get("rank") != rank or row.get("step") != step or row["phase"] not in HOST_PHASES:
            continue
        phase = row["phase"]
        if phase in host or row["mode"] != "prefill" or row.get("scheduled_tokens") != 8192:
            raise ValueError("Scheduler evidence is not a unique 8192-token Prefill chunk")
        host[phase] = {
            "duration_ms": (row["end_ns"] - row["start_ns"]) / 1e6,
            "native_step": row.get("scheduler_step"),
        }
    if host.keys() != HOST_PHASES:
        raise ValueError("Missing measured host timing or raw profile stop")

    top = sorted(
        ({"activity": name, "count": len(spans), "union_ms": interval_union(spans) / 1e6}
         for name, spans in groups.items()),
        key=lambda row: (-row["union_ms"], row["activity"]),
    )
    return {
        "step": step,
        "rank": rank,
        "device_clock": clock,
        "host_native_step": host["profiler.member"]["native_step"],
        "matched_device_activity_count": len(rows),
        "matched_device_union_ms": interval_union(windows) / 1e6,
        "first_to_last_mapped_device_span_ms":
            (max(end for _, end in windows) - min(start for start, _ in windows)) / 1e6,
        "host_intervals": host,
        "top_activity_unions": top[:10],
        "normalized_device_sha256": hashlib.sha256(device_raw).hexdigest(),
        "scheduler_sha256": hashlib.sha256(scheduler_raw).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--scheduler", type=Path, required=True)
    parser.add_argument("--prefill-step", type=int, choices=(1, 32), required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.device, args.scheduler, args.prefill_step), indent=2))


if __name__ == "__main__":
    main()
