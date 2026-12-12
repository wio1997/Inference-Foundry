"""Link one cold 256K worker marker to device activities and client timing."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from audit_following_prefill_device import coverage_us
from map_member_profile import CSV_FIELDS, link_activities, load_trace, time_us


def client_window(stage, capture, reader):
    runs = list((stage / "runtime/results/sglang").glob("*_sglang"))
    if not runs:
        return None
    run, = runs
    anchor = json.loads((run / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    start = capture["start_monotonic_ns"] / 1e9
    end = capture["end_monotonic_ns"] / 1e9
    assert start < end
    assert abs(capture["start_wall_ns"] / 1e9 - start - offset) < .05
    assert abs(capture["end_wall_ns"] / 1e9 - end - offset) < .05
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    read_streams = run_path(str(reader))["read_streams"]
    sources = []
    accepted = run / "accepted_phases.json"
    if accepted.exists():
        raw = accepted.read_bytes()
        sources.extend((run, phase, raw, True) for phase in json.loads(raw)["phase_checks"])
    for validation in (run / "compile_flagged_attempts").glob("*/raw_validation.json"):
        raw = validation.read_bytes()
        sources.append((validation.parent, json.loads(raw), raw, False))
    applicable = []
    for parent, phase, raw, steady in sources:
        clock = phase["SQLite_timestamp_contract"]
        assert clock["SQLite_contained_by_CLI_wall"]
        if not (clock["SQLite_first_request_wall"] <= start + offset < end + offset <= clock["SQLite_last_request_wall"]):
            continue
        expected = 16 if phase["phase"] == "warmup" else 32
        assert phase["input_tokens"] == 262144 and phase["output_tokens"] == 1024
        assert phase["successful"] == expected and phase["exact_actual_inputs_match_shared_dataset"]
        assert steady == (not phase["steady_activity"]["observed_activity"])
        streams = read_streams(parent, phase, load_times, expected_count=expected)
        initial = sorted(streams.values(), key=lambda row: row[0])[:16]
        origin = min(row[0] for row in initial)
        assert abs(clock["SQLite_first_request_wall"] - origin - offset) < .001
        first = min(row[1] for row in initial)
        applicable.append({"phase": phase["phase"], "steady_attempt": steady,
                           "phase_source_sha256": sha256(raw).hexdigest(),
                           "phase_details_sha256": phase["details_sha256"],
                           "requests_waiting_at_capture_start": sum(row[0] <= start < row[1] for row in initial),
                           "requests_streaming_at_capture_start": sum(row[1] <= start < row[-1] for row in initial),
                           "capture_start_from_first_submit_s": start - origin,
                           "capture_end_from_first_submit_s": end - origin,
                           "first_token_from_first_submit_s": first - origin,
                           "capture_before_first_token": end <= first})
    if not applicable:
        return None
    window, = applicable
    return window


def audit(stage, trace, kernels, reader, mapping, cohort="single"):
    root = stage / "runtime/c256-first-prefill"
    status = (root if cohort == "single" else root / cohort) / "TP4-receipt.json"
    raw = status.read_bytes()
    capture = json.loads(raw)
    assert capture["profiler_stopped"] and capture["marker_closed"] and capture["tp_rank"] == 4
    assert capture["attn_dp_rank"] == 1 and capture["request_input_tokens"] == 262144
    assert capture["locally_running_requests"] == int(cohort == "mixed") and capture["local_query_rows"] == 8192
    assert set(capture["global_num_tokens"]) == {8192}
    assert capture["input_prefix_tokens"] in ((131072, 139264, 147456) if cohort == "single" else (131072,))
    td, events = load_trace(trace)
    index, = (index for index, event in enumerate(events)
              if isinstance(event, dict) and event.get("ph") == "X" and event.get("name") == capture["marker"])
    marker = events[index]
    with kernels.open(encoding="utf-8-sig", newline="") as source:
        reader_csv = csv.DictReader(source)
        assert CSV_FIELDS <= set(reader_csv.fieldnames or ())
        counts, linked = link_activities(events, marker, enumerate(reader_csv, 2), 4)
    assert linked, "No device activity matched both a flow and the kernel export"
    starts = [(time_us(events[i], "ts"), time_us(events[i], "dur")) for i in linked]
    evidence = {
        "trace_sha256": td, "kernel_csv_sha256": sha256(kernels.read_bytes()).hexdigest(),
        "capture": capture, "marker_event": index, "verified_device_id": 4, "activity_count": dict(counts),
        "device_union_us": {"any": coverage_us((start, start + duration) for start, duration in starts)},
    }
    mapping.write_text(json.dumps(evidence, indent=2) + "\n")
    from audit_following_device_exclusive import analyze

    return {"capture_receipt_sha256": sha256(raw).hexdigest(), "client_window": client_window(stage, capture, reader),
            **analyze(mapping, trace, kernels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "trace", "kernels", "reader", "mapping"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cohort", choices=("single", "pure", "mixed"), default="single")
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
