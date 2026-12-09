"""Match a spare cold32K client's largest mixed gap to the actual following batch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def intersect(left, right, start, end):
    return max(0, min(right, end) - max(left, start))


def following_overlaps(rows, left, right, union_ns):
    records = []
    host_intervals = []
    for row in rows:
        if row["phase"] != "scheduler.result_wait":
            continue
        start, end = (row[k] for k in ("start_ns", "end_ns"))
        overlap = intersect(left, right, start, end)
        if not overlap:
            continue
        host_intervals.append((max(left, start), min(right, end)))
        result = {"prior_decode_step": row["step"], "prior_native_step": row.get("scheduler_step"),
                  "result_wait_overlap_ms": overlap / 1e6}
        if "following_batch_start_ns" in row:
            first = row["following_batch_start_ns"]
            last = row["following_batch_end_ns"]
            if not start <= first <= last <= end:
                raise ValueError("The following batch lies outside the previous result's wait")
            inside = []
            for sub in row["following_worker_calls"]:
                ls, rs = sub["start_ns"], sub["end_ns"]
                if not first <= ls <= rs <= last:
                    raise ValueError("A worker call lies outside its following batch")
                if intersect(left, right, ls, rs):
                    inside.append((max(left, ls), min(right, rs)))
            result.update(
                following_mode=row["following_batch_mode"], global_extend=row.get("following_global_extend"),
                following_native_step=row.get("following_scheduler_step"),
                following_extend_tokens=row.get("following_extend_tokens"),
                following_batch_overlap_ms=intersect(left, right, first, last) / 1e6,
                following_worker_overlap_ms=union_ns(inside) / 1e6,
                copy_before=row["copy_status_before_following"], copy_after=row["copy_status_after_following"],
            )
        records.append(result)
    return {"result_wait_union_ms": union_ns(host_intervals) / 1e6, "observations": records}


def clocks_align(clock_file, stage):
    proof = json.loads(clock_file.read_bytes())
    server, client = proof["service_runtime"], proof["aisbench_runtime"]
    if server["time_namespace"] != client["time_namespace"]:
        return False
    impl = "clock_gettime(CLOCK_MONOTONIC)"
    if server["monotonic"] != impl or client["perf_counter"] != impl:
        return False
    source = next((s for s in client["model_sources"] if s["file"] == "benchmark/models/output.py"), {})
    if not any("self.time_points.append(time.perf_counter())" in x["code"] for x in source.get("entries", [])):
        return False
    result, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    return proof["run_directory"] == result.parent.name


def audit(job, clock, interval_tools, stream_tools, timeline):
    if (job / "run.exit").read_text().strip() != "0":
        raise ValueError("The spare diagnostic did not complete")
    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    target = json.loads((job / "trace-target.json").read_bytes())
    interval_api = run_path(str(interval_tools))
    streams, receipt = interval_api["client_window"](
        stage, run_path(str(stream_tools))["formal"], run_path(str(timeline))["load_times"]
    )
    rid, identity = (target[key] for key in ("target_request_id", "input_sha256"))
    windows = interval_api["mixed_gaps"](streams, identity)
    if not windows:
        raise ValueError("The target did not overlap a mixed global gap")
    first, last, mixed_start, producers = windows[0]
    origin = min(t[0] for t in streams.values())
    clock_ok = clocks_align(clock, stage)
    results = []
    for line in (job / "request-trace.sha256").read_text().splitlines():
        expected, raw = line.split(maxsplit=1)
        path = Path(raw).resolve(strict=True)
        path.relative_to(stage / "runtime/request-trace")
        take = interval_api["summarize_trace"](
            path, expected, rid, streams[identity], (mixed_start, last), clock_ok
        )
        entry = {"ranks": take["ranks"], "trace_sha256": expected,
                 "full_host_capture": take["full_host_capture"],
                 "clock_and_http_boundary_passed": take["clock_proof_and_http_bracket_passed"],
                 "captured_steps": take["captured_steps"]}
        if take["full_host_capture"] and take["clock_proof_and_http_bracket_passed"]:
            rows = [json.loads(row) for row in path.read_text().splitlines()]
            entry.update(following_overlaps(rows, round(mixed_start * 1e9), round(last * 1e9),
                                            interval_api["union_ns"]))
        results.append(entry)
    if not results:
        raise ValueError("No scheduler trace resolved to the target")
    return {
        "scope": "Same-run spare-node host and client evidence. Device copy observations bracket readiness only.",
        "input_sha256": identity, "target_request_id": rid, "formal_receipt_sha256": receipt,
        "clock_capture_sha256": sha256(clock.read_bytes()).hexdigest(),
        "target_active_global_gap": {"start_seconds": first-origin, "total_ms": (last-first)*1000,
                                     "mixed_ms": (last-mixed_start)*1000, "streaming_before_gap": producers},
        "rank_details": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "clock", "interval_tools", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
