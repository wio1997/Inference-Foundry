"""Bind the captured Prefill step to the diagnostic client's initial wave."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def audit(stage, target_path, clock_path, formal, timeline):
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    target = json.loads(target_path.read_bytes())
    clock_raw = clock_path.read_bytes()
    clock = json.loads(clock_raw)
    assert clock["run_directory"] == accepted.parent.name
    service, client = clock["service_runtime"], clock["aisbench_runtime"]
    assert service["time_namespace"] == client["time_namespace"]
    assert service["monotonic"] == client["perf_counter"] == "clock_gettime(CLOCK_MONOTONIC)"
    recorder, = (source for source in client["model_sources"] if source["file"] == "benchmark/models/output.py")
    assert any("self.time_points.append(time.perf_counter())" in entry["code"] for entry in recorder["entries"])

    streams, accepted_sha = formal(accepted, timeline, 131072)
    initial = sorted(streams, key=lambda key: streams[key][0])[:16]
    key = target["input_sha256"]
    assert key in initial
    origin = min(row[0] for row in streams.values())
    trace = stage / "runtime/request-trace"
    status, = trace.glob("following-device-prefill-*.json")
    raw = status.read_bytes()
    profile = json.loads(raw)
    assert profile["related_previous_request"] == target["target_request_id"]
    assert profile["global_extend"] and profile["mode"] == "prefill" and profile["local_tokens"] == 8192
    assert profile["marker_closed"] and profile["profiler_stopped"]
    start, end = (profile[f"host_{boundary}_ns"] / 1e9 for boundary in ("start", "end"))
    assert origin < start < end <= max(row[-1] for row in streams.values())
    initial_complete = max(streams[i][1] for i in initial)
    trace_ranks = []
    for path in sorted(trace.glob("scheduler-*.jsonl")):
        terminal = json.loads(path.read_bytes().splitlines()[-1])
        assert terminal["phase"] == "capture.status" and terminal["request_id"] == target["target_request_id"]
        assert not terminal["dropped_events"] and terminal["dp_rank"] == profile["dp_rank"]
        trace_ranks.append(terminal["rank"])
    assert sorted(trace_ranks) == list(range(profile["rank"], profile["rank"] + 4))

    return {
        "scope": "Same CLOCK_MONOTONIC namespace. This places the captured host worker call in the "
                 "diagnostic client window. It does not equate the capture with the earlier scored gap or with kernel time.",
        "diagnostic_accepted_sha256": accepted_sha,
        "clock_proof_sha256": sha256(clock_raw).hexdigest(),
        "profiler_status_sha256": sha256(raw).hexdigest(),
        "following_native_step": profile["following_native_step"],
        "tp_ranks": sorted(trace_ranks),
        "call_start_from_client_origin_s": start - origin,
        "call_end_from_client_origin_s": end - origin,
        "host_elapsed_ms": (end-start) * 1e3,
        "profiled_target_first_from_client_origin_s": streams[key][1] - origin,
        "last_initial_first_from_client_origin_s": initial_complete - origin,
        "entire_call_before_last_initial_first": end <= initial_complete,
        "initial_clients_waiting_at_call_start": sum(streams[i][0] <= start < streams[i][1] for i in initial),
        "initial_clients_streaming_at_call_start": sum(streams[i][1] <= start < streams[i][-1] for i in initial),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "target", "clock", "formal_reader", "timeline_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.target, args.clock, run_path(str(args.formal_reader))["formal"],
                           run_path(str(args.timeline_reader))["load_times"]), indent=2))
