"""Partition the observed time between two Prefill dispatches."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PRIORITY = {stage: i for i, stage in enumerate(
    ("worker", "prepare_launch", "cpu_sequence_lengths", "forward_stream_wait", "resolve_forward_inputs",
     "recycle", "select", "sample", "ingest", "dispatch"))}


def partition(events, begin, end):
    covered = []
    for item in events:
        lo, hi = max(begin, item["start_ns"]), min(end, item["end_ns"])
        assert item["stage"] in PRIORITY and item["end_ns"] >= item["start_ns"]
        if lo < hi:
            covered.append((lo, hi, item))
    points = sorted({begin, end} | {point for lo, hi, _ in covered for point in (lo, hi)})
    totals = defaultdict(int)
    for a, b in zip(points, points[1:]):
        active = [row for lo, hi, row in covered if lo <= a and b <= hi]
        if active:
            first = min(active, key=lambda item: PRIORITY[item["stage"]])
            key = first["stage"] + (":" + first["mode"] if "mode" in first else "")
        else:
            key = "outside_instrumented_methods"
        totals[key] += b - a
    assert sum(totals.values()) == end - begin
    return {stage: elapsed / 1e6 for stage, elapsed in sorted(totals.items())}


def audit(stage, tools):
    capture = stage / "runtime/c256-scheduler-intervals/intervals.json"
    raw = capture.read_bytes()
    state = json.loads(raw)
    assert state["reason"] == "second_prefill" and not state["truncated"]
    assert (state["tp_rank"], state["attn_dp_rank"]) == (4, 1)
    first, last = state["first"], state["second"]
    assert (first["locally_running_requests"], last["locally_running_requests"]) == (0, 1)
    for anchor in (first, last):
        assert (anchor["input_prefix_tokens"], anchor["local_query_rows"]) == (131072, 8192)
        assert set(anchor["global_num_tokens"]) == {8192}
    begin, end = state["begin_ns"], state["end_ns"]
    assert end > begin and last["native_step"] > first["native_step"]
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    warm, = (item for item in json.loads(receipt.read_bytes())["phase_checks"] if item["phase"] == "warmup")
    assert (warm["successful"], warm["input_tokens"], warm["output_tokens"]) == (16, 262144, 1024)
    assert not warm["steady_activity"]["observed_activity"] and warm["exact_actual_inputs_match_shared_dataset"]
    clock = warm["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    assert clock["SQLite_first_request_wall"] <= state["begin_wall_ns"] / 1e9 < state["end_wall_ns"] / 1e9 <= clock["SQLite_last_request_wall"]
    anchor = json.loads((receipt.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    assert all(abs(state[field + "_wall_ns"] / 1e9 - value / 1e9 - offset) < .05
               for field, value in (("begin", begin), ("end", end)))
    load = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["read_streams"]
    streams = reader(receipt.parent, warm, load, expected_count=16)
    work = [row for row in state["events"] if row["stage"] == "worker" and begin <= row["start_ns"] < end]
    return {"scope": "TP4 host intervals in one qualified diagnostic warmup. The worker scope is nested in dispatch. Device time and overlap require linked NPU events.",
            "captured_sha256": sha256(raw).hexdigest(), "warmup_details_sha256": warm["details_sha256"],
            "overall_ms": (end - begin) / 1e6, "first_prefill": first, "second_prefill": last,
            "streaming_at_first_second": [sum(row[1] <= t / 1e9 < row[-1] for row in streams.values()) for t in (begin, end)],
            "local_worker_calls_by_mode": dict(Counter(row["mode"] for row in work)),
            "recorded_stage_calls": dict(Counter(row["stage"] for row in state["events"])),
            "exclusive_host_ms": partition(state["events"], begin, end)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
