"""Bind same-step DP host handoffs to accepted cold-64K client windows."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median, quantiles


MARKER = re.compile(rb"TASK18_EXTEND_HANDOFF (tp=\d+ dp=\d+ [^\r\n]+)")
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
LEADERS = {0: 0, 1: 4, 2: 8, 3: 12}
STAMP_KEYS = ("plan_ns", "chosen_ns", "worker_return_ns", "retire_start_ns", "retire_end_ns")


def native_steps(log, first, last, offset):
    grouped = defaultdict(dict)
    for match in MARKER.finditer(log):
        fields = dict(item.split("=", 1) for item in match[1].decode().split())
        row = {key: value if key in ("mode", "prior_mode") else int(value)
               for key, value in fields.items()}
        if not first <= row["wall_ns"] / 1e9 <= last:
            continue
        assert row["tp"] == LEADERS[row["dp"]]
        if not row["prior"] + 1 == row["step"]:
            continue
        stamps = [row[key] for key in STAMP_KEYS]
        assert stamps == sorted(stamps)
        assert row["before"] in (-1, 0, 1) and row["after"] in (-1, 0, 1)
        residual = abs((row["wall_ns"] - row["retire_end_ns"]) / 1e9 - offset)
        assert residual < 0.01, (row["step"], row["dp"], residual)
        assert row["dp"] not in grouped[row["step"]]
        grouped[row["step"]][row["dp"]] = row
    complete = [group for group in grouped.values() if group.keys() == LEADERS.keys()]
    assert complete, "No four-DP sample passed the native-step and clock checks"
    return complete, len(grouped) - len(complete)


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def coverage(gaps, intervals):
    union = merged(intervals)
    return sum(max(0.0, min(end, right) - max(start, left))
               for left, right in gaps for start, end in union)


def spans_ms(values):
    if not values:
        return None
    return {
        "median": median(values),
        "p95": quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
        "max": max(values),
    }


def summarize(rows, gaps):
    roles, copy_states = Counter(), Counter()
    worker, retire, plans = [], [], []
    by_mode = defaultdict(lambda: defaultdict(list))
    choose_spread, return_spread = [], []
    for group in rows:
        active = [row for row in group.values() if row["mode"] == "EXTEND" and row["tokens"] > 0]
        roles[len(active)] += 1
        for row in group.values():
            copy_states[f'{row["prior_mode"]}/{row["mode"]}:{row["before"]}->{row["after"]}'] += 1
            intervals = (
                ("plan", plans, "plan_ns", "chosen_ns"),
                ("worker", worker, "chosen_ns", "worker_return_ns"),
                ("retirement", retire, "retire_start_ns", "retire_end_ns"),
            )
            for label, windows, start_key, end_key in intervals:
                start, end = row[start_key], row[end_key]
                windows.append((start / 1e9, end / 1e9))
                by_mode[row["mode"]][label].append((end - start) / 1e6)
        chosen = [row["chosen_ns"] for row in group.values()]
        returned = [row["worker_return_ns"] for row in group.values()]
        choose_spread.append((max(chosen) - min(chosen)) / 1e6)
        return_spread.append((max(returned) - min(returned)) / 1e6)
    handoffs = merged(worker + retire)
    return {
        "complete_steps": len(rows),
        "steps_by_active_prefill_dp_count": dict(sorted(roles.items())),
        "copy_state_counts_by_previous_and_current_mode": dict(sorted(copy_states.items())),
        "host_window_ms_by_current_mode": {
            mode: {phase: spans_ms(vals) for phase, vals in timings.items()}
            for mode, timings in sorted(by_mode.items())
        },
        "within_step_chosen_spread_ms": spans_ms(choose_spread),
        "within_step_return_spread_ms": spans_ms(return_spread),
        "mixed_gap_count": len(gaps),
        "mixed_gaps_with_handoff_overlap": sum(
            any(max(left, start) < min(right, end) for start, end in handoffs) for left, right in gaps
        ),
        "mixed_gap_seconds": sum(end - start for start, end in gaps),
        "mixed_gap_plan_overlap_seconds": coverage(gaps, plans),
        "mixed_gap_worker_overlap_seconds": coverage(gaps, worker),
        "mixed_gap_retirement_overlap_seconds": coverage(gaps, retire),
        "mixed_gap_worker_or_retirement_overlap_seconds": coverage(gaps, handoffs),
    }


def audit(job, tools, replay):
    assert (job / "diagnostic.exit").read_text().strip() == "0"
    stage = Path((job / "candidate.path").read_text().strip())
    pin = json.loads((job / "launch-contrast.json").read_bytes())
    assert not pin["formal_scoring_eligible"] and pin["serving_arguments_unchanged"]
    assert sha256((stage / pin["scheduler_relative_path"]).read_bytes()).hexdigest() == pin["scheduler_sha256"]
    assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    phase, = (row for row in json.loads(accepted.read_bytes())["phase_checks"] if row["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    anchor = json.loads((accepted.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    clients, receipt = formal(accepted, load_times, 65536)
    submit = sorted(row[0] for row in clients.values())
    assert abs(submit[0] + offset - clock["SQLite_first_request_wall"]) < 0.001
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    rows, incomplete = native_steps(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"], offset)
    gap_reader = run_path(str(replay))["mixed_gaps"]
    gaps = [(start, end) for _, end, start in gap_reader(clients.values()) if end - start > 0.25]
    cut = submit[16]
    return {
        "scope": "Native same-step host observations during the instrumented cold-64K diagnostic. Worker and retirement windows may overlap across ranks. Coverage is temporal overlap.",
        "accepted_phases_sha256": receipt,
        "server_log_sha256": sha256(log).hexdigest(),
        "incomplete_steps": incomplete,
        "clock_anchor_sha256": sha256((accepted.parent / "clock_anchor.json").read_bytes()).hexdigest(),
        "all": summarize(rows, gaps),
        "before_first_refill": summarize(
            [group for group in rows if min(row["chosen_ns"] for row in group.values()) / 1e9 < cut],
            [(a, min(b, cut)) for a, b in gaps if a < cut],
        ),
        "after_first_refill": summarize(
            [group for group in rows if max(row["retire_end_ns"] for row in group.values()) / 1e9 >= cut],
            [(max(a, cut), b) for a, b in gaps if b > cut],
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "tools", "replay"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
