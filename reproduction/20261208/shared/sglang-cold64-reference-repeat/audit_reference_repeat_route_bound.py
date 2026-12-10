"""Bound routing for the cold-64K repeat's slowest completion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "repeat", "cohorts", "formal_reader", "timeline_reader",
                  "route_reader", "assignment_reader"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    raw = args.cohorts.read_bytes()
    cohort, = json.loads(raw)["comparisons"]
    target = cohort["last_candidate_request"]["input_sha256"]
    formal = run_path(str(args.formal_reader))["formal"]
    timeline = run_path(str(args.timeline_reader))["load_times"]
    routing = run_path(str(args.route_reader))
    assign = run_path(str(args.assignment_reader))["feasible_pinned_routes"]
    results = {}
    for name, stage, receipt in (
        ("control", args.control, cohort["control_accepted_sha256"]),
        ("candidate", args.repeat, cohort["candidate_accepted_sha256"]),
    ):
        expected = {
            "route_log_sha256": cohort["routing"][name]["log_sha256"],
            "accepted_phases_sha256": receipt,
        }
        records = routing["load"](stage, expected, formal, timeline, 65536)
        results[name] = routing["bound"](records, target, assign)
    print(json.dumps({
        "scope": "Every retained route belongs to a complete one-to-one client-to-route assignment "
                 "within the given clock allowance. This bounds possible assignments without joining IDs.",
        "cohort_sha256": sha256(raw).hexdigest(),
        "target_frozen_input_sha256": target,
        **results,
    }, indent=2))
