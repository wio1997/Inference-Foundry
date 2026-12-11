"""Bind the captured 8192-token worker to SQLite and the linked device activity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


def audit(job, tools, export):
    from audit_paired_extend_device import device

    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(job)
    if (job / "diagnostic.exit").read_text().strip() != "0":
        raise ValueError("Expected a clean diagnostic terminal state")
    runtime = stage / "runtime"
    accepted, = (runtime / "results/sglang").glob("*/accepted_phases.json")
    capture_path = runtime / "early-prefill/prof-active-tp0/capture.json"
    capture = json.loads(capture_path.read_bytes())
    if capture["local_prefill_tokens"] != 8192 or not capture["profile_stopped"]:
        raise ValueError("Expected a complete active Prefill capture")
    host = [json.loads(line) for line in (runtime / "early-prefill/extend-dp0.jsonl").read_bytes().splitlines()]
    row, = (item for item in host if item["step"] == capture["step"])
    if not row["forward_iter_matched"] or row["marker"] != capture["marker"]:
        raise ValueError("The captured frame disagrees with the scheduler iteration")
    log = (runtime / "baseline/sglang/server.log").read_bytes()
    pid, = set(re.findall(rb"\bDP0 TP0 EP0 PID(\d+)\]", log))
    capture["pid"] = int(pid)
    loader = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    requests, accepted_sha = formal(accepted, loader, 65536)
    timelines = list(requests.values())
    submits = sorted(x[0] for x in timelines)
    origin, refill = submits[0], submits[16]
    anchor = json.loads((accepted.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    begin = capture["host_start_ns"] / 1e9
    end = capture["host_end_ns"] / 1e9
    if abs(capture["wall_start_ns"] / 1e9 - begin - offset) > 0.012:
        raise ValueError("Profiler and SQLite host clocks do not align")
    if not origin <= begin < min(refill, end):
        raise ValueError("Profile did not begin before the first refill")
    frames = sorted({value for x in timelines for value in x[1:]})
    previous = max((value for value in frames if value <= begin), default=None)
    following = min((value for value in frames if value > begin), default=None)
    output = device(capture, export, job)
    return {"scope": "One profiled worker before first refill; profiling may perturb the observed gap. "
                     "Only linked host launch, device flow, and kernel-row intersections are counted.",
            "source_sha256": {"accepted_phases": accepted_sha, "server_log": sha256(log).hexdigest(),
                              "capture": sha256(capture_path.read_bytes()).hexdigest()},
            "client_relative_seconds": {"worker_begin": begin - origin, "worker_end": end - origin,
                                        "first_refill": refill - origin,
                                        "last_frame": None if previous is None else previous - origin,
                                        "next_frame": None if following is None else following - origin},
            "waiting_requests_at_worker_start": sum(x[0] <= begin < x[1] for x in timelines),
            "streaming_requests_at_worker_start": sum(x[1] <= begin < x[-1] for x in timelines),
            "device": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "tools", "export"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
