"""Estimate the cold-64K fusion thresholds if the main-host xLLM replay matches its standby result."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    source = path.read_bytes()
    return json.loads(source), sha256(source).hexdigest()


def project(matrix, comparison, control_gap):
    main, main_sha = read(matrix)
    spare, spare_sha = read(comparison)
    replay, replay_sha = read(control_gap)
    current, = (row for row in main["profiles"] if row["input_tokens"] == 65536)
    measured = current["measured"]
    fused = measured["fused_sglang"]
    replay_row = replay["profile"]
    assert replay_row["input_tokens"] == 65536
    assert abs(replay_row["original"]["output_tps"] - fused["output_tps"]) < .001
    assert main["concurrency"] == 16 and main["output_tokens"] == 1024
    standalone = {name: measured[name] for name in ("xllm", "deepinfer", "vllm", "stock_sglang")}

    def thresholds(engines):
        throughput = max(engines, key=lambda name: engines[name]["output_tps"])
        result = {"output_tps": {"source": throughput, "limit": 1.5 * engines[throughput]["output_tps"]}}
        for metric in fused["latency_ms"]:
            winner = min(engines, key=lambda name: engines[name]["latency_ms"][metric])
            result[metric] = {"source": winner, "limit": engines[winner]["latency_ms"][metric] * (2 / 3)}
        return result

    original = thresholds(standalone)
    assert abs(original["output_tps"]["limit"] - current["minimum_fusion_target_tps"]) < .001
    projected = thresholds({**standalone, "xllm": {"output_tps": spare["xllm_output_tps"],
                                                    "latency_ms": spare["xllm_latency_ms"]}})
    seconds = 32 * main["output_tokens"] / projected["output_tps"]["limit"]
    cap = replay_row["at_250ms"]
    checks = {key: (cap[key] >= row["limit"] if key == "output_tps" else cap[key] <= row["limit"])
              for key, row in projected.items()}
    return {"scope": "Counterfactual only. Replace the main-host xLLM row with the independently qualified standby row. The actual matrix remains independent.",
            "main_matrix_sha256": main_sha, "standby_comparison_sha256": spare_sha, "main_gap_replay_sha256": replay_sha,
            "current_targets": original, "projected_targets": projected,
            "current_fusion_wall_s": fused["client_wall_s"], "projected_fusion_max_wall_s": seconds,
            "projected_wall_reduction_needed_s": fused["client_wall_s"] - seconds,
            "projected_pass_at_counterfactual_250ms_gap_cap": checks,
            "mean_ttft_gap_at_counterfactual_250ms_cap_ms": cap["ttft_mean_ms"] - projected["ttft_mean_ms"]["limit"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "comparison", "control_gap"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(project(**vars(args)), indent=2, allow_nan=False))
