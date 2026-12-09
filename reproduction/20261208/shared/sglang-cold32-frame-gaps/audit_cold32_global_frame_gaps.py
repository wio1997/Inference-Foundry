"""Measure common client silence without summing overlapping per-request gaps."""

import argparse
import ast
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
import sys

DELAYS = (0.05, 0.1, 0.25, 0.5, 1.0)


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1 << 20), b""):
            checksum.update(data)
    return checksum.hexdigest()


def read_requests(details, loader):
    times_by_request = []
    hashes = {"details": sha256(details)}
    with ExitStack() as resources, details.open() as source:
        databases = {}
        for line in source:
            item = json.loads(line)
            if (item["success"], item["input_tokens"], item["output_tokens"]) != (True, 32768, 1024):
                raise ValueError("Unexpected request contract")
            name = item["db_name"]
            if Path(name).name != name:
                raise ValueError("Invalid database filename")
            if name not in databases:
                path = details.parent / "db_data" / name
                hashes[name] = sha256(path)
                databases[name] = resources.enter_context(
                    closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))
                )
            reference = item["time_points"]
            if isinstance(reference, str):
                reference = ast.literal_eval(reference)
            times = tuple(map(float, loader(databases[name], reference["__db_ref__"])))
            if len(times) < 3 or any(not a <= b for a, b in zip(times, times[1:])):
                raise ValueError("Invalid arrival or stream clock")
            times_by_request.append(times)
    if len(times_by_request) != 32:
        raise ValueError("Expected 32 retained requests")
    return times_by_request, hashes


def measure(requests, target):
    start = min(times[0] for times in requests)
    end = max(times[-1] for times in requests)
    # Include terminal timestamps as observed client activity, preserving a
    # conservative separation between epochs even if termination is its own frame.
    frames = sorted({time for times in requests for time in times[1:]})
    gaps = []
    for left, right in zip(frames, frames[1:]):
        streaming = sum(times[1] <= left < times[-1] for times in requests)
        if not streaming:
            continue
        arrivals = [times[0] for times in requests if left < times[0] < right]
        waiting_left = any(times[0] <= left < times[1] for times in requests)
        mixed_seconds = right - (left if waiting_left else min(arrivals, default=right))
        gaps.append((left - start, right - start, streaming, mixed_seconds))

    duration = end - start
    delays = []
    for threshold in DELAYS:
        saved = {"mixed_seconds": 0.0, "stream_only_seconds": 0.0}
        count = 0
        for left, right, _, mixed in gaps:
            excess = right - left - threshold
            if excess <= 0:
                continue
            count += 1
            excess_during_mixed = min(excess, mixed)
            saved["mixed_seconds"] += excess_during_mixed
            saved["stream_only_seconds"] += excess - excess_during_mixed
        counterfactual = duration - sum(saved.values())
        delays.append({
            "kept_seconds_per_global_gap": threshold,
            "global_gap_count": count,
            "removed_by_phase": saved,
            "replayed_wall_seconds": counterfactual,
            "replayed_tps": len(requests) * 1024 / counterfactual,
        })
    return {
        "formal_wall_seconds": duration,
        "formal_output_tps": len(requests) * 1024 / duration,
        "target_tps": target,
        "target_wall_seconds": len(requests) * 1024 / target,
        "target_wall_gap_seconds": duration - len(requests) * 1024 / target,
        "client_intervals_per_request": {
            "minimum": min(len(times) - 2 for times in requests),
            "median": statistics.median(len(times) - 2 for times in requests),
            "maximum": max(len(times) - 2 for times in requests),
        },
        "phase_interpretation": (
            "One merged clock per client. A gap is eligible when at least one stream is active at its left boundary. "
            "Hypothetical compression keeps the first threshold seconds of each gap, handles new arrivals within "
            "the gap, and removes only the remainder. A client frame interval is not a device or verification round."
        ),
        "cap_replays": delays,
        "largest_global_gaps": [
            {"from_seconds": left, "to_seconds": right, "streaming": count, "mixed_seconds": mixed}
            for left, right, count, mixed in sorted(gaps, key=lambda gap: gap[1] - gap[0], reverse=True)[:8]
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("details", type=Path)
    parser.add_argument("receipt_tools", type=Path)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--details-sha256", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.receipt_tools.resolve(strict=True)))
    from analyze_stream_timeline import load_times

    requests, hashes = read_requests(args.details, load_times)
    if hashes["details"] != args.details_sha256:
        raise ValueError("Details digest differs from the qualified receipt")
    result = measure(requests, args.target)
    result["source_sha256"] = hashes
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
