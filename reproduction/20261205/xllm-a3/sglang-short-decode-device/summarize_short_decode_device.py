"""Summarize one device-verified SGLang C4 Decode worker round."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from map_member_profile import scheduler_membership
from summarize_sglang_prefill_device_coverage import interval_union


def summarize(scheduler_path, device_path):
    scheduler_source = scheduler_path.read_bytes()
    scheduler = [(i, json.loads(line)) for i, line in enumerate(scheduler_source.splitlines(), 1)]
    member, *_ = scheduler_membership(scheduler)
    if member.get("mode") != "decode" or member.get("global_extend_for_profile") is not False:
        raise ValueError("Expected the pure Decode device profile")
    rank, step = member["rank"], member["step"]
    raw = device_path.read_bytes()
    activities = [json.loads(line) for line in raw.splitlines()]
    clock, = {row["clock"] for row in activities}
    groups = defaultdict(list)
    timeline = []
    for row in activities:
        bounds = row["start_ns"], row["end_ns"]
        if (
            not clock or row.get("phase") != "device.activity" or row.get("scope") != "batch"
            or (row.get("rank"), row.get("step")) != (rank, step)
            or row.get("request_ids") != member["request_ids"] or row.get("batch_size") != 4
            or not 0 <= bounds[0] < bounds[1]
        ):
            raise ValueError("A device activity does not match the C4 scheduler member")
        groups[row["name"]].append(bounds)
        timeline.append(bounds)
    host = {}
    for _, row in scheduler:
        if row.get("rank") == rank and row.get("step") == step and row.get("phase") in (
            "profiler.member", "profiler.raw_stop", "worker.forward_call", "scheduler.run_batch"
        ):
            phase = row["phase"]
            if phase in host:
                raise ValueError(f"Repeated host interval for {phase}")
            host[phase] = (row["end_ns"] - row["start_ns"]) / 1e6
    top = sorted(
        ({"activity": name, "calls": len(spans), "union_ms": interval_union(spans) / 1e6}
         for name, spans in groups.items()),
        key=lambda row: (-row["union_ms"], row["activity"]),
    )
    return {
        "scope": "Single pure C4 Decode worker round. This may contain both draft and target activity.",
        "rank": rank, "request_step": step, "native_step": member["scheduler_step"], "device_clock": clock,
        "device_activities": len(timeline),
        "device_union_ms": interval_union(timeline) / 1e6,
        "host_intervals_ms": host,
        "top_activity_unions": top[:12],
        "scheduler_sha256": sha256(scheduler_source).hexdigest(),
        "normalized_device_sha256": sha256(raw).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduler", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.scheduler, args.device), indent=2))
