"""Bound cold 32K makespan after removing TTFT and freely reassigning request slots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


RECEIPT_SHA = "7be709dc2863e31c9071caf9d898aaf36dfe9e0d8f1d99c714c28603e5b6381f"
TARGET_TPS = 618.521008247063
SLOTS = 16
OUTPUT_TOKENS = 1024


def capacity(durations, limit):
    shortest = min(durations)
    singles = [duration for duration in durations if duration + shortest > limit]
    work = sum(durations) - sum(singles)
    remaining = (SLOTS - len(singles)) * limit
    return {"maximum_request_s": max(durations), "minimum_request_s": shortest,
            "aggregate_request_s": sum(durations), "aggregate_capacity_s": SLOTS * limit,
            "forced_singleton_request_s": sorted(singles, reverse=True),
            "unused_capacity_in_forced_slots_s": len(singles) * limit - sum(singles),
            "remaining_request_s": work, "remaining_capacity_s": remaining,
            "necessary_capacity_test_passes": max(durations) <= limit and len(singles) <= SLOTS and work <= remaining}


def earliest_capacity_window(durations):
    low = max(max(durations), sum(durations) / SLOTS)
    high = sum(durations)
    for _ in range(60):
        mid = (low + high) / 2
        if capacity(durations, mid)["necessary_capacity_test_passes"]:
            high = mid
        else:
            low = mid
    return high


def audit(path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == RECEIPT_SHA
    data = json.loads(raw)
    formal, = (p for p in data["phases"] if p["phase"] == "formal" and p["input_tokens"] == 32768)
    assert (formal["valid_requests"], formal["output_tokens_per_request"], formal["peak_client_concurrency"]) == (32,1024,SLOTS)
    assert not formal["steady_activity"]["observed_activity"]
    timeline = formal["timestamps_s"]
    assert len(timeline) == 32 and all(row["start"] <= row["first_token"] < row["end"] for row in timeline)
    observed_wall = max(row["end"] for row in timeline) - min(row["start"] for row in timeline)
    assert abs(observed_wall - formal["client_duration_s"]) < 1e-6
    length = len(timeline) * OUTPUT_TOKENS
    limit = length / TARGET_TPS
    reports = {}
    for key, start in (("observed_request_duration", "start"), ("zero_ttft", "first_token")):
        durations = [row["end"] - row[start] for row in timeline]
        report = capacity(durations, limit)
        bound = earliest_capacity_window(durations)
        assert not report["necessary_capacity_test_passes"] and bound > limit
        report.update(work_sum_lower_bound_s=sum(durations) / SLOTS,
                      slot_packing_lower_bound_s=bound, optimistic_output_tps_upper_bound=length / bound,
                      min_uniform_request_duration_reduction_fraction=1-limit/bound)
        reports[key] = report
    return {"scope": "Independent, nonpreemptive client-slot packing. All requests are available immediately. "
                     "Device execution and batching latencies are held fixed at their observed values.",
            "source_receipt_sha256": RECEIPT_SHA, "request_count": len(timeline), "slots": SLOTS,
            "target_tps": TARGET_TPS, "target_wall_s": limit, "observed_wall_s": observed_wall,
            "observed_output_tps": length / observed_wall, "scenarios": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent_receipt", type=Path)
    print(json.dumps(audit(parser.parse_args().independent_receipt), indent=2, allow_nan=False))
