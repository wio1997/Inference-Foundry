#!/usr/bin/env python3
"""Quantify target-absent native submissions in the audited C16 diagnostic."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

WAIT = "scheduler.result_wait"
SUBMIT = "scheduler.run_batch"
EXPECTED = {
    "scheduler-397.jsonl": "4807042e4c357e5404ca82ab734fe192ae13ca9d0c81219830b1686cf5ee6551",
    "scheduler-416.jsonl": "c671021a9ef2f2298001bb1cdaf7865d3d136617a6e5d3e7b93ed91a833649e4",
    "scheduler-438.jsonl": "ce30a362d4c228e6d0e3dfeaf2b9df9429fb5608edf59db3a2b88c2b834f5429",
    "scheduler-458.jsonl": "163db8f1c4faf1269aae77bfe85cf7bc96756d7c6e3a6a04301b9d20673e610a",
}


def indexed(rows, phase):
    relevant = [row for row in rows if row["phase"] == phase and "scheduler_step" in row]
    out = {row["scheduler_step"]: row for row in relevant}
    if len(out) != len(relevant):
        raise ValueError(f"Duplicate native step for {phase}")
    return out


def per_rank(path, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected hash for {path.name}")
    rows = [json.loads(line) for line in data.splitlines()]
    rank, = {row["rank"] for row in rows}
    dp, = {row["dp_rank"] for row in rows}
    submitted = indexed(rows, SUBMIT)
    waits = indexed(rows, WAIT)
    ordered = sorted(submitted)
    next_seen = dict(zip(ordered, ordered[1:]))
    decode = {}
    for step, row in waits.items():
        if row["mode"] != "decode":
            continue
        if row["start_ns"] != submitted[step]["end_ns"]:
            raise ValueError("Unexpected result-wait boundary")
        successor = next_seen.get(step)
        wait_ns = row["end_ns"] - row["start_ns"]
        gap = successor - step if successor is not None else None
        after_recovery_ns = None
        if successor is not None:
            after_recovery_ns = submitted[successor]["start_ns"] - row["end_ns"]
        decode[step] = (gap, wait_ns, after_recovery_ns)
    return rank, dp, decode


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("events", type=Path)
    args = cli.parse_args()
    ranks = {
        rank: (dp, rows)
        for rank, dp, rows in (per_rank(args.events / name, sha) for name, sha in EXPECTED.items())
    }
    if set(ranks) != {4, 5, 6, 7} or {dp for dp, _ in ranks.values()} != {1}:
        raise ValueError("Expected four TP ranks from one DP group")
    reference = ranks[4][1]
    sequence = {step: row[0] for step, row in reference.items()}
    if any({step: row[0] for step, row in rows.items()} != sequence for _, rows in ranks.values()):
        raise ValueError("Ranks disagree about target-containing scheduler steps")
    histogram = Counter("final" if gap is None else str(gap) for gap in sequence.values())
    spread_by_gap = {}
    for gap in sorted({value for value in sequence.values() if value is not None}):
        steps = [step for step, value in sequence.items() if value == gap]
        rank_stats = {}
        for rank, (_, rows) in sorted(ranks.items()):
            rank_stats[str(rank)] = {
                "median_seconds": median(rows[step][1] / 1e9 for step in steps),
                "sum_seconds": sum(rows[step][1] for step in steps) / 1e9,
            }
        after_ns = [reference[step][2] for step in steps]
        spread_by_gap[str(gap)] = {
            "rank_wait": rank_stats,
            "rank_4_next_target_submit_before_recovery": sum(value < 0 for value in after_ns),
            "rank_4_median_next_target_submit_minus_recovery_ms": median(after_ns) / 1e6,
        }
    print(json.dumps({
        "scope": "Same fixed 256K SGLang C16 target across TP ranks, measured per rank without summation.",
        "trace_sha256": EXPECTED,
        "next_target_native_step_offsets": dict(histogram),
        "fixed_offset_cohorts": spread_by_gap,
    }, indent=2))


if __name__ == "__main__":
    main()
