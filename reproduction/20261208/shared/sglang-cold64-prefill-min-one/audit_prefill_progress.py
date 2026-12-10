"""Summarize cold-64K Prefill log progress against the formal SQLite clock."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def milestones(stage, audit, expected):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    phase, = (row for row in json.loads(accepted.read_bytes())["phase_checks"] if row["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    by_dp = {dp: [] for dp in range(4)}
    for line in (stage / "runtime/baseline/sglang/server.log").read_text(errors="replace").splitlines():
        event = audit["LEADER"].match(line)
        if event is None:
            continue
        stamp, dp, rank, message = event.groups()
        dp = int(dp)
        if int(rank) != 4 * dp or audit["PREFILL"].match(message) is None:
            continue
        timestamp = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
        if first <= timestamp and timestamp + 1 <= last:
            by_dp[dp].append(timestamp - first)
    ordered = sorted(t for times in by_dp.values() for t in times)
    assert len(ordered) == expected and all(by_dp.values())
    return {
        "prefill_batch_milestones_since_first_submission_s": {
            n: round(ordered[n - 1], 3) for n in (64, 128, 192, 224, 256) if n <= expected
        },
        "last_prefill_log_by_dp_since_first_submission_s": {
            dp: round(max(times), 3) for dp, times in by_dp.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "paired", "scheduler_log_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.paired.read_bytes()
    pair = json.loads(raw)
    audit = run_path(str(args.scheduler_log_reader))
    report = {
        "scope": "One TP leader per DP. Whole UTC log seconds within the formal SQLite "
                 "window. Milestones mark log events rather than kernel start or completion. "
                 "Decode acceptance is based on periodic log samples.",
        "paired_sha256": sha256(raw).hexdigest(),
    }
    for name, stage in (("control", args.control), ("candidate", args.candidate)):
        arm = audit["analyze"](stage, pair[f"{name}_accepted_sha256"])
        arm.update(milestones(stage, audit, arm["all"]["prefill_batches"]))
        report[name] = arm
    print(json.dumps(report, indent=2))
