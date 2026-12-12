"""Measure the primary two-wave run's aggregate pre-route latency budget."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean


ACCEPTED = "823e267f10237a796f4c11a61754977bc5092a9344fee86e507764bf7f90b302"
ROUTES = "7e07511a8f8cf880d57ab81bb0d7db69a52cf75f506bcc0bde2792d330508778"
TARGETS = "e281f484a73e2d38cff85f5fa706fb26a7255a198439843f4519dadb24d694ff"


def audit(stage, tools, targets):
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = receipt.read_bytes()
    target_raw = targets.read_bytes()
    routes_raw = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    assert (sha256(raw).hexdigest(), sha256(routes_raw).hexdigest(), sha256(target_raw).hexdigest()) == (ACCEPTED, ROUTES, TARGETS)
    phase, = (p for p in json.loads(raw)["phase_checks"] if p["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    first, last = (clock[k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams, _ = reader(receipt, load_times, 262144)
    rows = sorted(streams.values(), key=lambda row: row[0])
    starts = [r[0] - rows[0][0] for r in rows]
    assert len(rows) == 32 and abs(max(r[-1] for r in rows) - rows[0][0] - (last - first)) < .001
    events = sorted((event for event in map(json.loads, routes_raw.splitlines())
                     if first <= event["wall"] <= last), key=lambda event: event["wall"])
    assert len(events) == len({event["rid"] for event in events}) == 32
    assert Counter(event["selected"] for event in events[:16]) == {dp: 4 for dp in range(4)}
    offsets = [event["wall"] - first for event in events]
    assert all(submit <= route for submit, route in zip(starts[:16], offsets[:16]))
    assert offsets[15] < starts[16] <= offsets[16]
    profile, = (p for p in json.loads(target_raw)["profiles"] if p["input_tokens"] == 262144)
    target_s = profile["metrics"]["ttft_mean_ms"]["fusion_target"] / 1000
    average = mean(row[1] - row[0] for row in rows)
    pre_route_s = sum(offsets[:16]) - sum(starts[:16])
    needed_s = max(0.0, (average - target_s) * len(rows))
    return {"scope": "Aggregate first-16 pre-route window, with post-route timing held fixed only in the arithmetic bound.",
            "accepted_sha256": ACCEPTED, "router_log_sha256": ROUTES, "frozen_targets_sha256": TARGETS,
            "first_wave_submit_offset_s": starts[:16], "first_wave_route_offset_s": offsets[:16],
            "first_refill_submit_offset_s": starts[16], "first_refill_route_offset_s": offsets[16],
            "measured_ttft_mean_s": average, "target_ttft_mean_s": target_s,
            "first_wave_aggregate_pre_route_request_s": pre_route_s,
            "aggregate_ttft_reduction_required_request_s": needed_s,
            "hypothetical_first_wave_pre_route_fraction_to_remove": needed_s / pre_route_s}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "tools", "targets"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
