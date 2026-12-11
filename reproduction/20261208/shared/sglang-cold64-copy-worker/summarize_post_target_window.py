"""Measure the remaining host window once a preceding readback is observed ready."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from audit_copy_milestones import LEADERS, read_rank


def union_ns(intervals):
    end = total = 0
    for left, right in sorted(intervals):
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def analyze(job, tools):
    evidence = (job / "copy-milestones.json").read_bytes()
    qualified = json.loads(evidence)
    candidate = Path((job / "candidate.path").read_text().strip())
    accepted, = (candidate / "runtime/results/sglang").glob("*/accepted_phases.json")
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    streams, accepted_hash = formal(accepted, load_times, 65536)
    assert accepted_hash == qualified["accepted_phases_sha256"]
    submits = sorted(times[0] for times in streams.values())
    first, refill, last = (round(t * 1e9) for t in (submits[0], submits[16], max(t[-1] for t in streams.values())))
    root = candidate / "runtime/copy-milestones"
    ranks = {}
    for dp, tp in LEADERS.items():
        raw = (root / f"rank-{tp}.jsonl").read_bytes()
        assert sha256(raw).hexdigest() == qualified["capture_sha256_by_tp"][str(tp)]
        ranks[tp] = read_rank(raw, dp, first, last)
    steps = set.intersection(*(set(rows) for rows in ranks.values()))
    assert len(steps) == qualified["complete_four_dp_steps"]

    windows = []
    for step in steps:
        for rows in ranks.values():
            row = rows[step]
            samples = row["samples"]
            if samples[0][1] < refill or not row["disjoint"]:
                continue
            ready = next(sample for sample in samples if sample[3] is True)
            assert ready[0] in ("prefill_after_target", "idle_after_target")
            after_worker = next(sample for sample in samples if sample[0] == "after_worker")
            windows.append((ready[2], after_worker[1], samples[-1][1], row["mode"]))

    return {
        "scope": "Union of host intervals after the first successful query and before the unchanged worker or run_batch return. These intervals characterize a publication point after the target call; they are not measured latency savings.",
        "source_audit_sha256": sha256(evidence).hexdigest(),
        "after_refill_samples": len(windows),
        "after_refill_first_observed_ready_to_worker_return_union_seconds": union_ns((a, b) for a, b, _, _ in windows) / 1e9,
        "after_refill_first_observed_ready_to_run_batch_return_union_seconds": union_ns((a, c) for a, _, c, _ in windows) / 1e9,
        "active_extend_first_observed_ready_to_worker_return_union_seconds": union_ns(
            (a, b) for a, b, _, mode in windows if mode == "EXTEND") / 1e9,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(analyze(**vars(parser.parse_args())), indent=2, allow_nan=False))
