#!/usr/bin/env python3
"""Compare the original and two-donor SGLang recipes on audited C16 receipts."""

import argparse
import json
import math
from pathlib import Path

from compare_task18_four_tiers import METRICS, PROFILES, read_sglang
from export_xllm_formal_timeline import client_windows


def load_formal(path):
    metrics, missing, receipt = read_sglang(path)
    content = json.loads(path.read_bytes())
    if missing or not content["full4_verified"]:
        raise ValueError("A four-tier audited run is required for this comparison")
    phases = {phase["input_tokens"]: phase for phase in content["phases"] if phase["phase"] == "formal"}
    return metrics, phases, receipt


def compare(baseline_path, candidate_path):
    baseline, baseline_phases, baseline_receipt = load_formal(baseline_path)
    candidate, candidate_phases, candidate_receipt = load_formal(candidate_path)
    rows = []
    for length in PROFILES:
        original_times = baseline_phases[length]
        changed_times = candidate_phases[length]
        old_window = client_windows(original_times["timestamps_s"])
        new_window = client_windows(changed_times["timestamps_s"])
        old_wall = original_times["client_duration_s"]
        new_wall = changed_times["client_duration_s"]
        old_intervals = old_window["nonoverlapping_wall_seconds"]
        new_intervals = new_window["nonoverlapping_wall_seconds"]
        if not (math.isclose(sum(old_intervals.values()), old_wall, abs_tol=.001)
                and math.isclose(sum(new_intervals.values()), new_wall, abs_tol=.001)):
            raise ValueError("The recomputed client intervals do not cover the score window")
        rows.append({
            "input_tokens": length,
            "baseline": baseline[length],
            "fusion": candidate[length],
            "relative_change_pct": {
                key: 100 * (candidate[length][key] / baseline[length][key] - 1) for key in METRICS
            },
            "original_client_wall_s": old_wall,
            "fusion_client_wall_s": new_wall,
            "client_wall_delta_s": new_wall - old_wall,
            "client_interval_delta_s": {key: new_intervals[key] - old_intervals[key] for key in old_intervals},
        })
    return {
        "scope": "Original SGLang versus its two-donor candidate, frozen inputs, C16, 16 warmup and 32 formal requests of 1024 output tokens per tier",
        "baseline_receipt": baseline_receipt,
        "fusion_receipt": candidate_receipt,
        "profiles": rows,
        "three_framework_best_and_target_computed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))
