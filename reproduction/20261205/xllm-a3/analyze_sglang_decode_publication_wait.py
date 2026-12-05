#!/usr/bin/env python3
"""Quantify the target's overlap-loop wait on a single scheduler clock."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def union_ns(integers):
    total = end = 0
    for begin, stop in sorted(integers):
        if stop <= begin:
            continue
        total += max(0, stop - max(begin, end))
        end = max(end, stop)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    raw = args.events.read_bytes()
    rows = [json.loads(row) for row in raw.splitlines()]
    if len({row["clock"] for row in rows}) != 1 or len({row["rank"] for row in rows}) != 1:
        raise ValueError("Expected a single worker rank and scheduler clock")
    progress = [r for r in rows if r["phase"] == "scheduler.output_progress"]
    if not progress:
        raise ValueError("The scheduler trace contains no output-ID progress")
    first, last = progress[0]["end_ns"], progress[-1]["end_ns"]
    submitted = {r["scheduler_step"]: r for r in rows if r["phase"] == "scheduler.run_batch"}
    processing = {r["step"]: r for r in rows if r["phase"] == "scheduler.process_batch_result"}
    published_steps = {r["step"] for r in progress}
    groups = defaultdict(list)
    all_waits = []
    for wait in rows:
        if (wait["phase"], wait.get("mode")) != ("scheduler.result_wait", "decode"):
            continue
        result = processing[wait["step"]]
        if result["start_ns"] != wait["end_ns"]:
            raise ValueError("A wait did not end at its result-processing boundary")
        following = submitted.get(wait["scheduler_step"] + 1)
        if following is None:
            group = "following_submission_absent_from_target_trace"
        elif wait["start_ns"] <= following["start_ns"] <= following["end_ns"] <= wait["end_ns"]:
            group = "following_target_submission_within_wait"
        else:
            group = "following_target_submission_outside_wait"
        span = max(wait["start_ns"], first), min(wait["end_ns"], last)
        all_waits.append(span)
        groups[group].append((span, result["end_ns"] - result["start_ns"],
                              wait["step"] in published_steps))

    report = {
        "scope": "Target-only 910C C16 diagnostic, using one scheduler host clock. "
                 "Wait coverage is elapsed time within this trace, not device duration "
                 "or a predicted throughput gain.",
        "trace_sha256": sha256(raw).hexdigest(),
        "rank": rows[0]["rank"],
        "dp_rank": rows[0]["dp_rank"],
        "output_progress_steps": len(progress),
        "first_to_last_output_progress_seconds": (last - first) / 1e9,
        "decode_wait_interval_union_seconds": union_ns(all_waits) / 1e9,
        "groups": {},
    }
    for name, observations in sorted(groups.items()):
        report["groups"][name] = {
            "steps": len(observations),
            "steps_with_output_progress": sum(seen for _, _, seen in observations),
            "wait_union_seconds": union_ns(span for span, _, _ in observations) / 1e9,
            "result_processing_median_ms": median(ns for _, ns, _ in observations) / 1e6,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
