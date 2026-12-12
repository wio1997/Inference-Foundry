"""Bound which cold 128K and 256K client cohorts must improve."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


TARGETS_SHA = "e281f484a73e2d38cff85f5fa706fb26a7255a198439843f4519dadb24d694ff"
RECEIPTS = {
    131072: "dd8b275f4551809ae6ad34f4828c7e6f26b7c196cc311a2791f3beb5192acbea",
    262144: "0bef3a7677cdfd9f708466c425a1a1bbb0846bc83696a7d212cf1a86a23bf0e0",
}


def p99(values):
    ordered = sorted(values)
    index = 0.99 * (len(ordered) - 1)
    lower = int(index)
    return ordered[lower] + (ordered[lower + 1] - ordered[lower]) * (index - lower)


def required_reduction(changing, fixed, statistic, limit):
    def value(factor):
        return statistic([x * factor for x in changing] + fixed)

    if value(1) <= limit:
        return 0
    if value(0) > limit:
        return None
    feasible, infeasible = 0.0, 1.0
    for _ in range(60):
        trial = (feasible + infeasible) / 2
        if value(trial) <= limit:
            feasible = trial
        else:
            infeasible = trial
    return 1 - feasible


def profile(raw, gates, input_tokens, routing=None):
    digest = sha256(raw).hexdigest()
    assert digest == RECEIPTS[input_tokens]
    phase, = (p for p in json.loads(raw)["phases"] if p["phase"] == "formal" and p["input_tokens"] == input_tokens)
    assert (phase["valid_requests"], phase["output_tokens_per_request"], phase["peak_client_concurrency"]) == (32, 1024, 16)
    assert not phase["steady_activity"]["observed_activity"]
    rows = sorted(phase["timestamps_s"], key=lambda req: req["start"])
    assert len(rows) == 32 and all(req["start"] < req["first_token"] < req["end"] for req in rows)
    assert rows[15]["start"] < min(req["end"] for req in rows) <= rows[16]["start"]
    assert abs(phase["output_tokens_per_s"] - gates["output_tps"]["fusion_measured"]) < 1e-6
    metrics = {}
    for metric, samples in (
        ("ttft", [(req["first_token"] - req["start"]) * 1000 for req in rows]),
        ("tpot", [(req["end"] - req["first_token"]) * 1000 / 1023 for req in rows]),
    ):
        first, refill = samples[:16], samples[16:]
        for label, statistic in (("mean", mean), ("p99", p99)):
            key = f"{metric}_{label}_ms"
            threshold = gates[key]["fusion_target"]
            measured = statistic(samples)
            assert abs(measured - gates[key]["fusion_measured"]) <= 0.051
            metrics[key] = {
                "measured": measured, "target": threshold,
                "first_wave_only_minimum_uniform_reduction_fraction": required_reduction(first, refill, statistic, threshold),
                "refill_only_minimum_uniform_reduction_fraction": required_reduction(refill, first, statistic, threshold),
                "remaining_if_refill_costs_zero": statistic(first + [0] * len(refill)),
            }
    report = {
        "input_tokens": input_tokens, "source_receipt_sha256": digest,
        "measured_throughput": phase["output_tokens_per_s"], "target_throughput": gates["output_tps"]["fusion_target"],
        "client_duration_s": phase["client_duration_s"], "metrics": metrics,
    }
    if routing is not None:
        sqlite_details, = (fingerprint for name, fingerprint in phase["source_sha256"].items()
                           if name.endswith("_details.jsonl"))
        assert sqlite_details == routing["details_sha256"] and routing["input_tokens"] == input_tokens
        assert abs(phase["client_duration_s"] - routing["client_wall_s"]) < 0.001
        first_routes = routing["first_16_routes_offset_s"]
        first_submit = rows[0]["start"]
        starts = [row["start"] - first_submit for row in rows]
        assert len(first_routes) == 16 and all(a <= b for a, b in zip(starts[:16], sorted(first_routes)))
        assert max(first_routes) < starts[16] <= routing["next_route_offset_s"]
        # Sum is independent of the ordering of the matched request IDs:
        # every request routed before the first refill was in the first 16.
        removable_s = sum(first_routes) - sum(starts[:16])
        mean_metric = metrics["ttft_mean_ms"]
        required_s = (mean_metric["measured"] - mean_metric["target"]) * len(rows) / 1000
        report["first_wave_route_budget"] = {
            "first_wave_pre_route_wait_s": removable_s,
            "required_aggregate_ttft_reduction_s": required_s,
            "aggregate_residual_after_zero_pre_route_s": max(0, required_s - removable_s),
            "optimistic_ttft_mean_ms_after_zero_pre_route": mean_metric["measured"] - 1000 * removable_s / len(rows),
            "router_log_sha256": routing["router_log_sha256"],
        }
    return report


def audit(target_file, cold128, cold256, routing=None):
    targets = target_file.read_bytes()
    assert sha256(targets).hexdigest() == TARGETS_SHA
    gates = {row["input_tokens"]: row["metrics"] for row in json.loads(targets)["profiles"]}
    route_rows = {} if routing is None else {row["input_tokens"]: row for row in json.loads(routing.read_bytes())}
    report = {
        "scope": "Selected independent client receipts. Durations of the first or refill 16 are scaled uniformly, holding the other cohort fixed. The result describes latency requirements only.",
        "targets_sha256": TARGETS_SHA, "null_reduction": "Even reducing this cohort to zero does not meet the threshold.",
        "profiles": [profile(path.read_bytes(), gates[n], n, route_rows.get(n))
                     for path, n in ((cold128, 131072), (cold256, 262144))],
    }
    if routing is not None:
        report["routing_collection_sha256"] = sha256(routing.read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target_file", "cold128", "cold256"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--routing", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
