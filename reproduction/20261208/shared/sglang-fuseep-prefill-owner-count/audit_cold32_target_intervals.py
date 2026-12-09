"""Bind a cold 32K AISBench stream to its captured SGLang scheduler request."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

PROFILE = 32768
FIXED_ANSWERS = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"
PHASES = {
    "scheduler.select", "scheduler.between_steps", "scheduler.run_batch",
    "worker.forward_call", "scheduler.result_wait", "scheduler.process_batch_result",
}
COVERAGE_FIELDS = (
    "pending_results", "dropped_events", "missing_selection_steps", "missing_worker_steps",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def client_window(stage, read_formal, load_times):
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    streams, receipt_hash = read_formal(receipt, load_times, PROFILE)
    if digest(stage / f"fixed-answer-{PROFILE}.json") != FIXED_ANSWERS:
        raise ValueError("Fixed answers do not match the selected cold32K reference")
    return streams, receipt_hash


def mixed_gaps(streams, target):
    frames = sorted({stamp for stream in streams.values() for stamp in stream[1:]})
    active = streams[target]
    spans = []
    for left, right in zip(frames, frames[1:]):
        if not active[1] <= left < right <= active[-1]:
            continue
        waiting = [time[1] for time in streams.values() if time[0] <= left < time[1]]
        arrivals = [time[0] for time in streams.values() if left < time[0] < right]
        mixed_start = left if waiting else min(arrivals, default=right)
        if mixed_start < right:
            count = sum(time[1] <= left < time[-1] for time in streams.values())
            spans.append((left, right, mixed_start, count))
    return sorted(spans, key=lambda gap: gap[1] - gap[2], reverse=True)


def union_ns(intervals):
    total = 0
    previous_end = None
    for start, end in sorted(intervals):
        start = max(start, previous_end) if previous_end is not None else start
        if end > start:
            total += end - start
            previous_end = end
    return total


def summarize_trace(path, expected_hash, rid, stream, interval, clocks_match):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError("Scheduler JSONL differs from the device-run manifest")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    clock, = {row["clock"] for row in rows}
    for row in rows:
        members = [row["request_id"]] if row["scope"] == "request" else row["request_ids"]
        if members != [rid] or row["start_ns"] > row["end_ns"]:
            raise ValueError("Scheduler trace includes unexpected membership or malformed timing")
    status, = (row for row in rows if row["phase"] == "capture.status")
    progress = sorted((row for row in rows if row["phase"] == "scheduler.output_progress"),
                      key=lambda row: row["start_ns"])
    output_checks = [row["output_tokens"] for row in progress]
    complete = (status["name"].endswith("host capture closed")
                and not any(status.get(key, 0) for key in COVERAGE_FIELDS)
                and status["captured_steps"] == status["linked_results"] > 0
                and bool(output_checks) and output_checks == sorted(output_checks))
    queued = [row for row in rows if row["phase"] == "queue.initial"]
    # Bounds from the observed HTTP transaction catch a wrong clock even when the
    # same namespace was expected. Queue admission can be delayed by the service.
    bracket = (bool(progress and queued)
               and stream[0] <= queued[0]["start_ns"] / 1e9
               and progress[-1]["end_ns"] / 1e9 <= stream[-1] + 0.01
               and queued[0]["start_ns"] / 1e9 <= stream[1])
    result = {
        "trace_sha256": expected_hash,
        "ranks": {key: status[key] for key in ("rank", "dp_rank", "pp_rank") if key in status},
        "clock": clock,
        "status": status["name"],
        "full_host_capture": complete,
        "captured_steps": status["captured_steps"],
        "linked_results": status["linked_results"],
        "runtime_output_ids": output_checks[-1] if output_checks else None,
        "initial_queue_ms": (queued[0]["end_ns"] - queued[0]["start_ns"]) / 1e6 if queued else None,
        "batch_modes": dict(Counter(row["mode"] for row in rows if row["phase"] == "scheduler.run_batch")),
        "clock_proof_and_http_bracket_passed": clocks_match and bracket,
    }
    if not (clocks_match and bracket) or interval is None:
        return result
    left, right = [round(stamp * 1e9) for stamp in interval]
    by_phase = defaultdict(list)
    affected_steps = {}
    for row in rows:
        if row["phase"] not in PHASES:
            continue
        start, end = max(row["start_ns"], left), min(row["end_ns"], right)
        if start >= end:
            continue
        by_phase[row["phase"]].append((start, end))
        if row["phase"] in ("scheduler.run_batch", "scheduler.between_steps"):
            entry = affected_steps.setdefault(row["step"], {})
            entry[row["phase"]] = {
                "overlap_ms": (end - start) / 1e6,
                **{key: row[key] for key in ("mode", "batch_size", "scheduled_tokens",
                                             "prior_result_step", "unselected_cycles") if key in row},
            }
    result["mixed_interval"] = {
        "observed_ns_union_ms_by_phase": {key: union_ns(parts) / 1e6 for key, parts in sorted(by_phase.items())},
        "any_named_host_interval_ms": union_ns([part for parts in by_phase.values() for part in parts]) / 1e6,
        "target_token_growth_events_inside": [
            {"step": row["step"], "after_mixed_start_ms": (row["start_ns"] - left) / 1e6,
             "output_tokens": row["output_tokens"], "delta": row["output_tokens_delta"]}
            for row in progress if left <= row["start_ns"] <= right],
        "target_steps": [{"step": step, **fields} for step, fields in sorted(affected_steps.items())],
    }
    return result


def audit(job, previous, stream_tools, timeline, clock_proof):
    if (job / "run.exit").read_text().strip() != "0":
        raise ValueError("The field trace did not complete")
    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    target = json.loads((job / "trace-target.json").read_bytes())
    pin = json.loads((job / "rid-binding.json").read_bytes())
    if pin["target_request_id"] != target["target_request_id"] or pin["replay_matches"]["formal"]["matches"] != 1:
        raise ValueError("The marked request does not uniquely identify the frozen input")
    read_formal = run_path(str(stream_tools))["formal"]
    load_times = run_path(str(timeline))["load_times"]
    before, base_hash = client_window(previous, read_formal, load_times)
    fresh, traced_hash = client_window(stage, read_formal, load_times)
    if base_hash != target["measurement_receipt_sha256"] or before.keys() != fresh.keys():
        raise ValueError("The traced wave differs from the approved cold32K workload")
    source = json.loads(clock_proof.read_bytes()) if clock_proof.is_file() else {}
    clocks_match = (
        source.get("server_client_same_time_namespace") is True
        and source.get("server_clock") == source.get("client_clock") == "CLOCK_MONOTONIC"
        and source.get("run_directory") == next((stage / "runtime/results/sglang").iterdir()).name
    )
    key, rid = target["input_sha256"], target["target_request_id"]
    current_gaps = mixed_gaps(fresh, key)
    current = current_gaps[0] if current_gaps else None
    interval = (current[2], current[1]) if current else None
    def describe(streams, gap):
        if gap is None:
            return None
        origin = min(row[0] for row in streams.values())
        left, right, mixed, count = gap
        return {"client_elapsed_s": left - origin, "global_silence_ms": (right-left)*1e3,
                "mixed_silence_ms": (right-mixed)*1e3, "producing_streams_before_gap": count}
    traces = []
    for line in (job / "request-trace.sha256").read_text().splitlines():
        expected, file = line.split(maxsplit=1)
        path = Path(file).resolve(strict=True)
        path.relative_to(stage / "runtime/request-trace")
        traces.append(summarize_trace(path, expected, rid, fresh[key], interval, clocks_match))
    if not traces:
        raise ValueError("No target scheduler process wrote a trace")
    return {
        "scope": "冷 32K 单机 C16 诊断。仅将同一时钟下的客户端空档和目标请求主机事件对齐。主机事件可重叠，设备耗时和其他请求执行需各自的证据。",
        "input_sha256": key,
        "target_request_id": rid,
        "selected_formal_receipt_sha256": base_hash,
        "traced_formal_receipt_sha256": traced_hash,
        "clock_proof_sha256": digest(clock_proof) if clocks_match else None,
        "matched_frozen_inputs": len(fresh),
        "initial_wave_contains_target": key in sorted(fresh, key=lambda identity: fresh[identity][0])[:16],
        "historical_selected_gap": {"client_elapsed_s": target["gap_from_client_start"],
                                    "global_silence_ms": target["interrupt_seconds"]*1e3},
        "trace_run_longest_target_active_mixed_gap": describe(fresh, current),
        "traced_processes": traces,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "previous", "stream_tools", "timeline", "clock_proof"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
