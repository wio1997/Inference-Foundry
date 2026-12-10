"""Reconstruct first-wave prefill report cadence from verified scheduler logs."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from runpy import run_path
from statistics import median


LOG_LINE = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+ PID\d+\] "
    r"Prefill batch(?: \[\d+\])?, (?P<payload>.*)"
)
FIELD = {
    "new": re.compile(r"#new-token: (\d+)"),
    "replay": re.compile(r"#replay-token: (\d+)"),
    "cached": re.compile(r"#cached-token: (\d+)"),
    "running": re.compile(r"#running-req: (\d+)"),
    "rate": re.compile(r"input throughput \(token/s\): (\d+\.\d+)"),
}
REPORTER_SHA256 = "c50bf1947202c540e13bc5051ece541c2c619ed8ab3d2435677b414b33cb2a49"


def prefill_reports(source, begin, end):
    per_dp = defaultdict(list)
    for line in source.decode(errors="replace").splitlines():
        match = LOG_LINE.match(line)
        if not match:
            continue
        stamp = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc).timestamp()
        if not math.floor(begin) <= stamp <= math.floor(end):
            continue
        payload = match["payload"]
        fields = {key: pattern.search(payload) for key, pattern in FIELD.items()}
        assert all(fields[name] is not None for name in ("new", "cached", "running", "rate"))
        per_dp[int(match[2])].append({
            "wall_second": stamp,
            "new": int(fields["new"][1]),
            "replay": int(fields["replay"][1]) if fields["replay"] else 0,
            "cached": int(fields["cached"][1]),
            "running": int(fields["running"][1]),
            "rate": float(fields["rate"][1]),
        })
    return per_dp


def cohort(reports, run_start, last_route_s):
    assert len(reports) == 64
    assert all(r["new"] == 8192 and r["cached"] == 0 and r["rate"] > 0.005 for r in reports)
    # Each displayed rate divides this report's computed tokens by the
    # elapsed time since the prior report. Skip the first rate of a run.
    gaps = [(row["new"] + row["replay"]) / row["rate"] for row in reports[1:]]
    times = [0.0]
    for gap in gaps:
        times.append(times[-1] + gap)
    low = max(row["wall_second"] - run_start - at for row, at in zip(reports, times))
    high = min(row["wall_second"] + 1 - run_start - at for row, at in zip(reports, times))
    # Rate-display rounding contributes a bounded reconstruction error.
    # Log formatting can add latency after perf_counter() but before emission.
    error = sum(0.005 * (r["new"] + r["replay"]) / (r["rate"] * (r["rate"] - 0.005))
                for r in reports[1:])
    logger_allowance = 0.025
    assert max(last_route_s, low-error-logger_allowance) <= high+error+logger_allowance
    low = max(last_route_s, low-error-logger_allowance)
    high = high+error+logger_allowance
    return {
        "scheduled_new_tokens": sum(row["new"] for row in reports),
        "scheduled_replay_tokens": sum(row["replay"] for row in reports),
        "running_req_counts": dict(sorted(Counter(r["running"] for r in reports).items())),
        "rate_rounding_bound_s": error,
        "first_report_s": [low, high],
        "first_to_last_report_s": times[-1],
        "milestones": [
            {"completed_log_reports": end, "prefill_input_tokens_reported": 8192 * end,
             "elapsed_from_first_request_s": [low+times[end-1], high+times[end-1]],
             "report_gap_median_s": median(gaps[max(0, end-17):end-1]),
             "from_previous_milestone_s": times[end-1]-times[max(0, end-17)]}
            for end in (16, 32, 48, 64)
        ],
    }


def read_arm(stage, expected, formal, load_times):
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    streams, receipt_hash = formal(receipt, load_times, 131072)
    assert receipt_hash == expected["accepted_phases_sha256"]
    phase = next(row for row in json.loads(receipt.read_bytes())["phase_checks"]
                 if row["phase"] == "formal" and row["input_tokens"] == 131072)
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    start, end = (clock[name] for name in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    submit = min(ts[0] for ts in streams.values())
    first_wave = sorted(streams.values(), key=lambda ts: ts[0])[:16]
    assert len(streams) == 32 and abs(max(ts[-1] for ts in streams.values()) - submit - (end-start)) < .001
    route_file = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    assert sha256(route_file).hexdigest() == expected["route_log_sha256"]
    routes = sorted((r for r in map(json.loads, route_file.splitlines()) if start <= r["wall"] <= end),
                    key=lambda r: r["wall"])
    assert len(routes) == len({r["rid"] for r in routes}) == 32
    assert Counter(r["selected"] for r in routes[:16]) == {dp:4 for dp in range(4)}
    cutoff = routes[16]["wall"]
    first_tokens = sorted(ts[1]-submit for ts in first_wave)
    assert first_tokens[-1] < cutoff-start
    source = (stage/"runtime/baseline/sglang/server.log").read_bytes()
    reports = prefill_reports(source, start, cutoff)
    assert set(reports) == set(range(4))

    results = {}
    for dp, rows in sorted(reports.items()):
        first_route = next(row["wall"]-start for row in routes if row["selected"] == dp)
        if len(rows) > 64:
            trailing = rows[64:]
            assert all(row["wall_second"] == math.floor(cutoff) for row in trailing)
            record = cohort(rows[:64], start, first_route)
            assert record["milestones"][-1]["elapsed_from_first_request_s"][1] < cutoff - start
            record["coarse_cutoff_refill_reports_excluded"] = len(trailing)
        else:
            record = cohort(rows, start, first_route)
        results[dp] = record
    return {
        "accepted_phases_sha256":receipt_hash, "server_log_sha256":sha256(source).hexdigest(),
        "route_log_sha256":expected["route_log_sha256"], "first_refill_route_s":cutoff-start,
        "first_16_last_route_s":routes[15]["wall"]-start,
        "initial_client_first_token_s":first_tokens,"dp_report_timeline":results,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "pair", "formal_reader", "timeline_reader"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--candidate-label", default="dynamic_batch_tokenizer")
    cfg = cli.parse_args()
    formal=run_path(str(cfg.formal_reader))["formal"]
    times=run_path(str(cfg.timeline_reader))["load_times"]
    pair=json.loads(cfg.pair.read_bytes())
    result={
        "scope":"Bounded first-wave scheduler reporting timestamps. Each rank-zero TP leader reports its DP group. Cumulative input counts and report cadence are not request IDs, NPU kernel durations, or decode-only intervals.",
        "metrics_reporter_sha256":REPORTER_SHA256,
        "baseline":read_arm(cfg.baseline,pair["baseline"],formal,times),
        cfg.candidate_label:read_arm(cfg.candidate,pair[cfg.candidate_label],formal,times),
    }
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
