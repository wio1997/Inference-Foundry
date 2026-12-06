#!/usr/bin/env python3
"""Bound the cold C16 replay wall time using accepted client timestamps."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


CONCURRENCY = 16
REQUESTS = 32
OUTPUT_TOKENS = 1024
LOWER_BOUND = "fusion-current-lower-bound.json"
FUSION = "sglang-two-donor-fusion-4tier-audited-receipt.json"
ENGRAM = "sglang-256k-fuseep-off-audited.json"


def read(directory, name):
    raw = (directory / name).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def durations(phase, metrics):
    if (phase["valid_requests"], phase["output_tokens_per_request"],
            phase["peak_client_concurrency"], metrics["configured_concurrency"]) != (
            REQUESTS, OUTPUT_TOKENS, CONCURRENCY, CONCURRENCY):
        raise ValueError("Unexpected request, output, or concurrency count")
    if phase["steady_activity"]["observed_activity"]:
        raise ValueError("Compilation or profiler activity in the scored interval")
    rows = phase["timestamps_s"]
    if len(rows) != REQUESTS:
        raise ValueError("Missing request timestamps")
    events, before, after = [], [], []
    for row in rows:
        start, first, end = (row[name] for name in ("start", "first_token", "end"))
        if not all(map(math.isfinite, (start, first, end))) or not start <= first <= end or start == end:
            raise ValueError("Invalid start, first-token, or completion timestamp")
        events.extend(((start, 1), (end, -1)))
        before.append(first - start)
        after.append(end - first)
    active = peak = 0
    for _, change in sorted(events):
        active += change
        if active < 0:
            raise ValueError("A client completed before starting")
        peak = max(peak, active)
    if active or peak != CONCURRENCY:
        raise ValueError("Client timestamp concurrency does not match C16")
    wall = max(time for time, _ in events) - min(time for time, _ in events)
    if not math.isclose(wall, phase["client_duration_s"], abs_tol=1e-6):
        raise ValueError("Client endpoints disagree with the accepted wall time")
    return before, after, wall


def fixed_phase_bound(samples, target_wall):
    total = sum(samples)
    bound = max(max(samples), total / CONCURRENCY)
    return {
        "average_seconds": mean(samples),
        "longest_seconds": max(samples),
        "request_slot_seconds": total,
        "earliest_possible_batch_end_seconds": bound,
        "output_tps_ceiling": REQUESTS * OUTPUT_TOKENS / bound,
        "exceeds_target_even_if_other_phase_were_zero": bound > target_wall,
    }


def analyze(directory):
    lower, lower_hash = read(directory, LOWER_BOUND)
    fusion, fusion_hash = read(directory, FUSION)
    engram, engram_hash = read(directory, ENGRAM)
    rows = []
    for profile in lower["profiles"]:
        length = profile["input_tokens"]
        source = engram["audited"] if length == 262144 else fusion
        phase, = (row for row in source["phases"]
                  if row["input_tokens"] == length and row["phase"] == "formal")
        metric, = (row for row in source["formal_metrics"] if row["input_tokens"] == length)
        before, after, wall = durations(phase, metric)
        measured_tps = REQUESTS * OUTPUT_TOKENS / wall
        if not math.isclose(measured_tps, profile["candidate_tps"], abs_tol=0.001):
            raise ValueError("Measured throughput differs from the selected candidate receipt")
        required = profile["fusion_tps_requirement_lower_bound"]
        target_wall = REQUESTS * OUTPUT_TOKENS / required
        mean_budget = target_wall * CONCURRENCY / REQUESTS
        rows.append({
            "input_tokens": length,
            "candidate": profile["observed_candidate"],
            "current_wall_seconds": wall,
            "provisional_target_tps": required,
            "provisional_wall_budget_seconds": target_wall,
            "average_request_latency_budget_seconds": mean_budget,
            "if_time_before_first_token_is_unchanged_max_mean_stream_seconds": mean_budget - mean(before),
            "time_before_first_token": fixed_phase_bound(before, target_wall),
            "time_after_first_token": fixed_phase_bound(after, target_wall),
        })
    if {row["input_tokens"] for row in rows} != {32768, 65536, 131072, 262144}:
        raise ValueError("Incomplete frozen profile set")
    return {
        "scope": "Algebraic bound from accepted SGLang client intervals, with 32 requests and a client ceiling of 16. Removing one phase while freezing the observed durations of the other phase is a counterfactual, not a device-performance claim. A scheduler change can change both observed phases. The TPS target is provisional until all same-host baselines qualify.",
        "source_sha256": {LOWER_BOUND: lower_hash, FUSION: fusion_hash, ENGRAM: engram_hash},
        "profiles": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.receipts_dir), indent=2))


if __name__ == "__main__":
    main()
