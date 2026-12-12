"""Bound the number of cold 32K requests a localized optimization must improve."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, quantiles


RECEIPT_SHA = "f5a25d0ff07f6b8e08e7c8a656a376c0315c6a3c76a7ddcbea3def8259c4042d"
TARGETS_SHA = "e281f484a73e2d38cff85f5fa706fb26a7255a198439843f4519dadb24d694ff"
SLOTS = 16
REQUESTS = 32
OUTPUTS = 1024


def p99(values):
    return quantiles(values, n=100, method="inclusive")[98]


def latency_bound(values, metric, limit):
    descending = sorted(values, reverse=True)
    for count in range(len(values) + 1):
        optimistic = metric([0.0] * count + descending[count:])
        if optimistic <= limit:
            return {"minimum_requests_requiring_change": count, "optimistic_metric_ms": optimistic}
    raise AssertionError("Zero latency must satisfy the latency gate")


def packing_can_still_fit(nonzero_durations, wall):
    if not nonzero_durations:
        return True
    if max(nonzero_durations) > wall:
        return False
    shortest = min(nonzero_durations)
    # An unmodified request this long cannot share a slot with any other
    # unmodified request and consumes the full slot in the relaxed accounting.
    occupancy = sum(wall if duration + shortest > wall else duration for duration in nonzero_durations)
    return occupancy <= SLOTS * wall


def throughput_bound(durations, limit):
    descending = sorted(durations, reverse=True)
    wall = REQUESTS * OUTPUTS / limit
    for count in range(len(durations) + 1):
        if packing_can_still_fit(descending[count:], wall):
            return {"minimum_requests_requiring_change": count, "target_wall_s": wall,
                    "unchanged_duration_work_s": sum(descending[count:])}
    raise AssertionError("Deleting every duration must satisfy the occupancy bound")


def audit(receipt, targets):
    raw, target_raw = receipt.read_bytes(), targets.read_bytes()
    assert sha256(raw).hexdigest() == RECEIPT_SHA and sha256(target_raw).hexdigest() == TARGETS_SHA
    data, target_data = json.loads(raw), json.loads(target_raw)
    formal, = (phase for phase in data["phases"] if phase["phase"] == "formal" and phase["input_tokens"] == 32768)
    assert (formal["valid_requests"], formal["output_tokens_per_request"], formal["peak_client_concurrency"]) == (REQUESTS, OUTPUTS, SLOTS)
    assert not formal["steady_activity"]["observed_activity"]
    requests = formal["timestamps_s"]
    assert len(requests) == REQUESTS and all(r["start"] <= r["first_token"] < r["end"] for r in requests)
    ttft = [(r["first_token"] - r["start"]) * 1000 for r in requests]
    tpot = [(r["end"] - r["first_token"]) * 1000 / (OUTPUTS - 1) for r in requests]
    wall = max(r["end"] for r in requests) - min(r["start"] for r in requests)
    measured_tps = REQUESTS * OUTPUTS / wall
    gates, = (p["metrics"] for p in target_data["profiles"] if p["input_tokens"] == 32768)
    limit = gates["output_tps"]["fusion_target"]
    assert math.isclose(measured_tps, gates["output_tps"]["fusion_measured"], rel_tol=1e-6)
    results = {"output_tps": throughput_bound([r["end"] - r["start"] for r in requests], limit)}
    for name, values, metric in (("ttft_mean_ms", ttft, mean), ("ttft_p99_ms", ttft, p99),
                                 ("tpot_mean_ms", tpot, mean), ("tpot_p99_ms", tpot, p99)):
        observed = metric(values)
        assert abs(gates[name]["fusion_measured"] - observed) <= 0.051
        target = gates[name]["fusion_target"]
        results[name] = {"measured_ms": observed, "target_ms": target, **latency_bound(values, metric, target)}
    return {"scope": "Necessary lower bounds for localized improvements. Modify the largest contributors to each metric to zero, allow unlimited reassignment of sixteen client slots before the first request, and retain every other request's observed latency. Bounds are per metric and do not prove that modifying that many requests is sufficient.",
            "receipt_sha256": RECEIPT_SHA, "target_matrix_sha256": TARGETS_SHA,
            "measured_tps": measured_tps, "target_tps": limit, "metrics": results,
            "minimum_requests_for_joint_target_under_relaxation": max(
                metric["minimum_requests_requiring_change"] for metric in results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("targets", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
