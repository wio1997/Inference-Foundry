"""Replay joint targets using selected requests and disjoint client phases."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, quantiles


PHASES = ("waiting_only", "mixed", "streaming_only", "idle")
METRICS = ("output_tps", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read_receipt(path, selected, provenance):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    assert path.name == selected["formal_receipt_file"]
    assert provenance[path.name] == digest
    return json.loads(payload), digest


def phase_times(requests, endpoints):
    cumulative = {phase: 0.0 for phase in PHASES}
    timestamps = {endpoints[0]: cumulative.copy()}
    for start, end in zip(endpoints, endpoints[1:]):
        waiting = any(submit <= start < first for submit, first, _ in requests)
        streaming = any(first <= start < done for _, first, done in requests)
        phase = ("mixed" if streaming else "waiting_only") if waiting else (
            "streaming_only" if streaming else "idle"
        )
        cumulative[phase] += end - start
        timestamps[end] = cumulative.copy()
    return timestamps


def p99(values):
    return quantiles(values, n=100, method="inclusive")[98]


def replay(requests, cumulative, retained):
    def scaled_time(point):
        return sum(cumulative[point][phase] * retained[phase] for phase in PHASES)

    series = [(scaled_time(start), scaled_time(first), scaled_time(end))
              for start, first, end in requests]
    ttft = [(first - start) * 1000 for start, first, _ in series]
    tpot = [(end - first) * 1000 / 1023 for _, first, end in series]
    wall = max(end for _, _, end in series) - min(start for start, _, _ in series)
    return {
        "wall_s": wall, "output_tps": len(series) * 1024 / wall if wall else None,
        "ttft_mean_ms": mean(ttft), "ttft_p99_ms": p99(ttft),
        "tpot_mean_ms": mean(tpot), "tpot_p99_ms": p99(tpot),
    }


def meets(key, value, target):
    return (value is None or value >= target) if key == "output_tps" else value <= target


def minimum_reduction(evaluate, target, keys):
    def passes(removed):
        result = evaluate(removed)
        return all(meets(key, result[key], target[key]) for key in keys)

    if passes(0):
        return 0.0
    if not passes(1):
        return None
    left, right = 0.0, 1.0
    for _ in range(45):
        middle = (left + right) / 2
        if passes(middle):
            right = middle
        else:
            left = middle
    return right


def audit(path, references, selected, provenance):
    receipt, digest = read_receipt(path, selected["measured"]["fused_sglang"], provenance)
    length = selected["input_tokens"]
    phase, = (record for record in receipt["phases"]
              if record["input_tokens"] == length and record["phase"] == "formal")
    assert (phase["valid_requests"], phase["output_tokens_per_request"],
            phase["peak_client_concurrency"]) == (32, 1024, 16)
    assert not phase["steady_activity"]["observed_activity"]
    requests = [(row["start"], row["first_token"], row["end"]) for row in phase["timestamps_s"]]
    assert all(start <= first <= end for start, first, end in requests)
    assert len(requests) == 32
    endpoints = sorted({time for row in requests for time in row})
    cumulative = phase_times(requests, endpoints)
    original = replay(requests, cumulative, dict.fromkeys(PHASES, 1.0))
    assert abs(original["wall_s"] - phase["client_duration_s"]) < 1e-6
    for key in METRICS:
        tolerance = 0.001 if key == "output_tps" else 0.051
        assert abs(original[key] - references[key]["fusion_measured"]) < tolerance, (
            length, key, original[key], references[key]["fusion_measured"]
        )
    targets = {key: references[key]["fusion_target"] for key in METRICS}
    cases = (("waiting_only",), ("mixed",), ("streaming_only",),
             ("waiting_only", "mixed"), ("mixed", "streaming_only"))
    scenarios = []
    for changed in cases:
        def evaluate(removed):
            retained = {phase: 1 - removed if phase in changed else 1 for phase in PHASES}
            return replay(requests, cumulative, retained)

        complete = evaluate(1)
        scenarios.append({
            "compressed_phases": changed,
            "time_removed_fraction_to_reach": {
                **{key: minimum_reduction(evaluate, targets, (key,)) for key in METRICS},
                "all": minimum_reduction(evaluate, targets, METRICS),
            },
            "if_phases_took_zero_time": complete,
            "still_missed_with_zero_time": [key for key in METRICS
                                          if not meets(key, complete[key], targets[key])],
        })
    return {
        "input_tokens": length, "selected_receipt_sha256": digest,
        "wall_s_by_client_phase": cumulative[endpoints[-1]], "original": original,
        "targets": targets, "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("receipts", nargs=4, type=Path)
    args = parser.parse_args()
    target_bytes = args.targets.read_bytes()
    selection_bytes = args.selection.read_bytes()
    targets = {row["input_tokens"]: row["metrics"] for row in json.loads(target_bytes)["profiles"]}
    selection = json.loads(selection_bytes)
    profiles = sorted(selection["profiles"], key=lambda row: row["input_tokens"])
    provenance = {row["file"]: row["sha256"] for row in selection["provenance"]["fused_sglang"]}
    print(json.dumps({
        "scope": ("The same monotonic client-clock transform is applied to every request. "
                  "Request order and output lengths remain fixed. Client phase duration "
                  "does not identify the engine work responsible for it."),
        "targets_sha256": sha256(target_bytes).hexdigest(),
        "selection_sha256": sha256(selection_bytes).hexdigest(),
        "profiles": [audit(path, targets[selected["input_tokens"]], selected, provenance)
                     for path, selected in zip(args.receipts, profiles, strict=True)],
    }, indent=2))


if __name__ == "__main__":
    main()
