"""Recount feasible aligned verify tiers from the frozen four-DP trace."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path

from audit_cold32_dspark_cohorts import request_bindings


STATE_SHA = "2ff424a8e2a538f706e0d8425b61d3fdd04ad516a9384976964d40514148b4eb"
COHORT_SHA = "f6dece6efb44042e22aed597b5ec5a1eeaa3a47c8b1755c1347e22d10d7ff01b"
WIDTH = 5


def aligned(rows):
    return ((rows + 3) // 4) * 4


def prior_width(history):
    if len(history) < 8:
        return WIDTH
    committed = sum(history)
    if committed < 20:
        return 3
    return 4 if committed < 24 else WIDTH


def audit(stage, cohort_path):
    cohort_raw = cohort_path.read_bytes()
    assert sha256(cohort_raw).hexdigest() == COHORT_SHA
    cohort = json.loads(cohort_raw)
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    receipt = accepted.read_bytes()
    assert sha256(receipt).hexdigest() == cohort["accepted_phases_sha256"]
    formal, = (p for p in json.loads(receipt)["phase_checks"] if p["phase"] == "formal")
    clock = formal["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    matches = request_bindings(log, {r["input_sha256"] for r in cohort["requests"]},
                               clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    slow = {matches[r["input_sha256"]] for r in cohort["requests"][:8]}
    wanted = set(matches.values())
    raw = (stage / "dspark-state.raw.json").read_bytes()
    assert sha256(raw).hexdigest() == STATE_SHA
    states = json.loads(raw)["internal_states"]
    assert len(states) == 4
    by_step = defaultdict(dict)
    history = defaultdict(lambda: deque(maxlen=8))
    for dp, state in enumerate(states):
        recorder = state["dspark_info_record"]
        assert (recorder["simulate_acc_len"] or 0) <= 0
        for record in sorted(recorder["records"], key=lambda row: row["forward_ct"]):
            rows = record.get("reqs") or ()
            ids = [sha256(row["rid"].encode()).hexdigest() for row in rows if row.get("rid")]
            if len(ids) != len(rows) or not ids or not set(ids) <= wanted:
                continue
            assert len(ids) == record["bs"] and record["mode"] == "static"
            widths = []
            for rid, row in zip(ids, rows):
                assert row["verify_len"] == WIDTH and 1 <= row["acc_len"] <= WIDTH
                previous = history[rid]
                widths.append((rid, row["acc_len"], prior_width(previous)))
                previous.append(row["acc_len"])
            step = record["forward_ct"]
            assert dp not in by_step[step]
            by_step[step][dp] = widths
    complete = [groups for groups in by_step.values() if len(groups) == 4]
    assert complete

    policies = ("historical_only", "uniform_four", "oracle_no_clip")
    baseline, graph = Counter(), {key: Counter() for key in policies}
    losses = {key: Counter() for key in policies}
    original = Counter()
    for groups in complete:
        base = aligned(max(WIDTH * len(rows) for rows in groups.values()))
        baseline[base] += 1
        for key in policies:
            dp_widths = []
            for rows in groups.values():
                total = 0
                for rid, committed, predicted in rows:
                    group = "slow_eight" if rid in slow else "remaining"
                    width = predicted if key == "historical_only" else (4 if key == "uniform_four" else committed)
                    total += width
                    losses[key][group] += max(0, committed - width)
                    if key == policies[0]:
                        original[group] += committed
                dp_widths.append(total)
            graph[key][aligned(max(dp_widths))] += 1
    base_rows = sum(rows * n for rows, n in baseline.items())
    return {
        "scope": "Frozen proposal prefixes only. Includes native forward steps with all four DP groups observed in formal requests. Higher missing-data phases are excluded. No changed decode trajectories, scheduling, step time or TPS are modeled.",
        "source_cohort_sha256": COHORT_SHA, "source_native_state_sha256": STATE_SHA,
        "matched_formal_requests": len(wanted), "steps_with_all_four_dp": len(complete),
        "unchanged_width_on_four_row_grid": baseline, "original_committed_tokens": original,
        "policies": {key: {"projected_graph_buckets": graph[key],
                           "verified_rows_saved": base_rows - sum(rows * n for rows, n in graph[key].items()),
                           "committed_tokens_clipped": losses[key]} for key in policies},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("cohort_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
