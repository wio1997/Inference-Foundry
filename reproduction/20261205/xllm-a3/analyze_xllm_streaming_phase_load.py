"""Measure client stream activity over the qualified xLLM mixed phase."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

from analyze_xllm_completion_window import read_qualified_streams


def state(waiting, streaming):
    if waiting:
        return "mixed" if streaming else "waiting_only"
    return "streaming_only" if streaming else "idle"


def analyze(proof_path, timeline_path, stream_reader):
    proof_raw = proof_path.read_bytes()
    proof = json.loads(proof_raw)
    client = json.loads(timeline_path.read_bytes())["phase"]
    request = proof["request"]
    if (request["phase"] != "formal" or not proof["steady_activity_passed"]
            or not proof["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("Expected verified steady cold formal data")
    load_times = runpy.run_path(str(stream_reader))["load_times"]
    database_sha, streams = read_qualified_streams(proof_path.parent, request, client, load_times)
    changes = defaultdict(lambda: [0, 0, 0])
    starts = min(t[0] for t in streams)
    frame_points = set()
    for times in streams:
        start, first, end = times[0], times[1], times[-1]
        changes[start][0] += 1
        changes[first][0] -= 1
        changes[first][1] += 1
        changes[end][1] -= 1
        for instant in times[1:-1]:
            changes[instant][2] += 1
            frame_points.add(instant)

    waiting = streaming = 0
    previous = starts
    groups = defaultdict(lambda: {"wall_s": 0.0, "stream_s": 0.0, "frame_timestamps": 0})
    for instant, (next_waiting, next_streaming, frames) in sorted(changes.items()):
        elapsed = instant - previous
        group = groups[state(waiting, streaming)]
        group["wall_s"] += elapsed
        group["stream_s"] += elapsed * streaming
        waiting += next_waiting
        streaming += next_streaming
        groups[state(waiting, streaming)]["frame_timestamps"] += frames
        previous = instant
    if waiting or streaming:
        raise ValueError("Unbalanced request-state intervals")
    for group in groups.values():
        if group["stream_s"]:
            group["frame_timestamps_per_stream_s"] = group["frame_timestamps"] / group["stream_s"]

    ordered_frames = sorted(frame_points)
    begin, end = max(((a, b) for a, b in zip(ordered_frames, ordered_frames[1:])
                      if any(t[1] <= a < b <= t[-1] for t in streams)), key=lambda pair: pair[1] - pair[0])
    return {
        "scope": "Client SSE timestamps over observed request states. Frame counts do not count generated tokens.",
        "input_tokens": request["input_tokens"], "database_sha256": database_sha,
        "qualification_sha256": sha256(proof_raw).hexdigest(),
        "states": {name: group for name, group in groups.items() if group["wall_s"] or group["frame_timestamps"]},
        "longest_gap_with_live_stream_s": end - begin,
        "longest_gap_relative_s": [begin - starts, end - starts],
        "streams_at_gap_start": sum(t[1] <= begin < t[-1] for t in streams),
        "first_tokens_pending_at_gap_start": sum(t[0] <= begin < t[1] for t in streams),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validated", "client", "stream_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.validated, args.client, args.stream_reader), indent=2))
