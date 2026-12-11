"""Qualify Decode result readiness intervals in the diagnostic source clock."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


LEADERS = {0: 0, 1: 4, 2: 8, 3: 12}
FIXED_ANSWER = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def read_rank(raw, dp, first, last):
    result = {}
    for line in raw.splitlines():
        row = json.loads(line)
        assert row["dp"] == dp and row["tp"] == LEADERS[dp]
        samples = row["samples"]
        assert samples[0][0] == "before_run_batch" and samples[-1][0] == "after_run_batch"
        if samples[0][1] < first or samples[-1][2] > last:
            continue
        assert row["previous_step"] < row["step"] and row["step"] not in result
        stamps = [stamp for _, start, end, _ in samples for stamp in (start, end)]
        assert stamps == sorted(stamps)
        known_states = [value for _, _, _, value in samples if value is not None]
        assert all(type(value) is bool for value in known_states)
        assert known_states == sorted(known_states), "Recorded event was reused or became unready"
        if row["previous_step"] + 1 == row["step"]:
            result[row["step"]] = row
    return result


def interval(row):
    samples = row["samples"]
    ready = next((sample for sample in samples if sample[3] is True), None)
    pending = next((sample for sample in reversed(samples) if sample[3] is False), None)
    if ready is None:
        return None
    return {
        "stage": ready[0],
        "positive_query_ends_ns": ready[2],
        "bracket_ms": (ready[2] - pending[1]) / 1e6 if pending is not None else None,
        "ready_before_return_query_ms": max(0, samples[-1][1] - ready[2]) / 1e6,
        "known_ready_before_worker": any(
            sample[0] == "before_worker" and sample[3] is True for sample in samples
        ),
    }


def group_report(rows):
    states = [interval(row) for row in rows]
    known = [state for state in states if state is not None]
    pre_return = [state["ready_before_return_query_ms"] for state in known
                  if state["ready_before_return_query_ms"] > 0]
    brackets = [state["bracket_ms"] for state in known if state["bracket_ms"] is not None]
    per_query = [(end - start) / 1e3 for row in rows for _, start, end, _ in row["samples"]]
    return {
        "records": len(rows),
        "disjoint": sum(row["disjoint"] for row in rows),
        "with_target_layer_samples": sum(any(sample[0].startswith("target_layer_") for sample in row["samples"])
                                         for row in rows),
        "sampled_stages": dict(Counter(stage for row in rows for stage, *_ in row["samples"])),
        "first_ready_by_stage": dict(Counter(state["stage"] if state else "not_observed" for state in states)),
        "ready_before_worker": sum(state["known_ready_before_worker"] for state in known),
        "ready_before_return_query": len(pre_return),
        "ready_before_return_query_ms_median": median(pre_return) if pre_return else None,
        "ready_transition_bracket_ms_median": median(brackets) if brackets else None,
        "event_query_us_median": median(per_query) if per_query else None,
    }


def audit(job, tools, require_layer=False, require_worker=False):
    assert (job / "diagnostic.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip())
    proof = json.loads((job / "source-binding.json").read_bytes())
    assert proof["formal_scoring_eligible"] is False and proof["serving_arguments_unchanged"]
    assert sha256((candidate / proof["scheduler_relative_path"]).read_bytes()).hexdigest() == proof["scheduler_sha256"]
    assert sha256((candidate / "fixed-answer-65536.json").read_bytes()).hexdigest() == FIXED_ANSWER
    accepted, = (candidate / "runtime/results/sglang").glob("*/accepted_phases.json")
    phase_checks = json.loads(accepted.read_bytes())["phase_checks"]
    for kind, count in (("warmup", 16), ("formal", 32)):
        phase, = (phase for phase in phase_checks if phase["phase"] == kind)
        assert (phase["input_tokens"], phase["output_tokens"], phase["successful"]) == (65536, 1024, count)
        assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    raw_anchor = (accepted.parent / "clock_anchor.json").read_bytes()
    anchor = json.loads(raw_anchor)
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    streams, accepted_sha = formal(accepted, load_times, 65536)
    submit = sorted(t[0] for t in streams.values())
    assert abs(submit[0] + offset - clock["SQLite_first_request_wall"]) < 0.001
    first, last, refill = (round(t * 1e9) for t in (submit[0], max(t[-1] for t in streams.values()), submit[16]))
    root = candidate / "runtime/copy-milestones"
    assert sha256((root / "copy_milestones.py").read_bytes()).hexdigest() == proof["probe_sha256"]
    arm = json.loads((root / "arm.json").read_bytes())
    assert arm["cli_start_ns"] / 1e9 <= clock["SQLite_first_request_wall"] + .001
    captures = {dp: (root / f"rank-{tp}.jsonl").read_bytes() for dp, tp in LEADERS.items()}
    rows_by_rank = {dp: read_rank(raw, dp, first, last) for dp, raw in captures.items()}
    complete = set.intersection(*(set(rows) for rows in rows_by_rank.values()))
    assert complete
    groups = defaultdict(list)
    all_ready = 0
    for step in sorted(complete):
        step_rows = [rows[step] for rows in rows_by_rank.values()]
        step_stages = []
        for row in step_rows:
            stage = "after_refill" if row["samples"][0][1] >= refill else "before_refill"
            groups[f'{stage}/{row["mode"]}'].append(row)
            step_stages.append(stage)
        states = [interval(row) for row in step_rows]
        if all(stage == "after_refill" for stage in step_stages):
            all_ready += all(state and state["known_ready_before_worker"] for state in states)
    assert groups["after_refill/EXTEND"]
    summary = {key: group_report(rows) for key, rows in sorted(groups.items()) if rows}
    if require_layer:
        active = summary["after_refill/EXTEND"]
        assert active["with_target_layer_samples"] == active["records"], "Native Ascend model method was not sampled"
    if require_worker:
        active = summary["after_refill/EXTEND"]
        checkpoints = ("prefill_entry", "prefill_after_kv_placement", "prefill_after_target",
                       "prefill_after_target_tp_sync", "prefill_after_draft_kv_inject")
        assert all(active["sampled_stages"].get(key) == active["records"] for key in checkpoints), (
            "DSpark prefill source milestones were not sampled on every active record"
        )
    return {
        "scope": "One diagnostic C16 replay. Nonblocking queries bracket the host-observed copy event on one rank per DP. Earlier readiness is not measured wall-time recovery or proof that result processing is safe inside the worker.",
        "formal_scoring_eligible": False,
        "complete_four_dp_steps": len(complete),
        "after_refill_full_four_dp_steps_ready_before_worker": all_ready,
        "capture_sha256_by_tp": {LEADERS[dp]: sha256(raw).hexdigest() for dp, raw in captures.items()},
        "captured_step_counts_by_tp": {LEADERS[dp]: len(rows) for dp, rows in rows_by_rank.items()},
        "clock_anchor_sha256": sha256(raw_anchor).hexdigest(),
        "accepted_phases_sha256": accepted_sha,
        "fixed_answer_sha256": FIXED_ANSWER,
        "after_refill_s": (refill - first) / 1e9,
        "by_stage_and_mode": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tools", type=Path)
    parser.add_argument("--require-layer", action="store_true")
    parser.add_argument("--require-worker", action="store_true")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
