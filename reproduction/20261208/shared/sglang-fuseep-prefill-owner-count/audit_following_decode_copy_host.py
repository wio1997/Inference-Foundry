"""Audit the host boundaries of a following batch and the previous Decode copy."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def union(intervals):
    covered = 0
    right = 0
    for start, end in sorted(intervals):
        covered += max(0, end - max(start, right))
        right = max(right, end)
    return covered


def audit(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("The trace differs from the closed launcher manifest")
    rows = [json.loads(row) for row in payload.splitlines()]
    coverage, = (row for row in rows if row["phase"] == "capture.status")
    if not coverage["name"].endswith("host capture closed"):
        raise ValueError("The target trace did not close")
    if coverage["captured_steps"] != coverage["linked_results"] or coverage["dropped_events"]:
        raise ValueError("Trace results are missing")
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] != "scheduler.result_wait" or "following_batch_start_ns" not in row:
            continue
        left, right = row["following_batch_start_ns"], row["following_batch_end_ns"]
        if not row["start_ns"] <= left <= right <= row["end_ns"]:
            raise ValueError("Following call is outside the previous result's interval")
        calls = [(span["start_ns"], span["end_ns"]) for span in row["following_worker_calls"]]
        if any(not left <= start <= stop <= right for start, stop in calls):
            raise ValueError("Worker host call lies outside its batch")
        groups[row.get("following_global_extend"), row["following_batch_mode"]].append(
            (row, right - left, union(calls)))
    entries = []
    for (glob, local), values in sorted(groups.items(), key=lambda p: str(p[0])):
        states = Counter((r["copy_status_before_following"], r["copy_status_after_following"])
                         for r, _, _ in values)
        entries.append({
            "global_extend": glob, "local_mode": local, "recorded_intervals": len(values),
            "copy_transitions": [{"before": before, "after": after, "count": count}
                                 for (before, after), count in sorted(states.items())],
            "local_extend_tokens": sorted({r["following_extend_tokens"] for r, _, _ in values
                                           if "following_extend_tokens" in r}),
            "host_batch_call_p50_ms": median(total for _, total, _ in values) / 1e6,
            "nested_worker_calls_union_p50_ms": median(host for _, _, host in values) / 1e6,
            "other_host_batch_time_p50_ms": median(total - host for _, total, host in values) / 1e6,
        })
    return {"rank": coverage["rank"], "dp_rank": coverage["dp_rank"],
            "trace_sha256": expected, "steps": coverage["captured_steps"], "following_batches": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    if (args.job / "run.exit").read_text().strip() != "0":
        raise ValueError("The diagnostic launcher did not complete")
    stage = Path((args.job / "candidate.path").read_text().strip()).resolve(strict=True)
    traces = []
    for line in (args.job / "request-trace.sha256").read_text().splitlines():
        checksum, file = line.split(maxsplit=1)
        path = Path(file).resolve(strict=True)
        path.relative_to(stage / "runtime/request-trace")
        traces.append(audit(path, checksum))
    if not traces or not any(t["following_batches"] for t in traces):
        raise ValueError("No previous Decode was observed around a following batch")
    print(json.dumps({"scope":"Same-run host boundaries and two instantaneous device copy queries. "
                             "An event changing from pending to ready gives a bracket only. "
                             "Host worker calls are not device time.",
                      "rank_traces": traces}, indent=2))


if __name__ == "__main__":
    main()
