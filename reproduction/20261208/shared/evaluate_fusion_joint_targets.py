"""Evaluate the four-tier fusion target from a qualified same-host matrix."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


STANDALONES = ("stock_sglang", "vllm", "deepinfer", "xllm")
LATENCY = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
LENGTHS = (32768, 65536, 131072, 262144)


def metric(row, name):
    value = row["output_tps"] if name == "output_tps" else row["latency_ms"][name]
    if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"Invalid qualified value for {name}")
    return value


def evaluate(raw):
    source = json.loads(raw)
    if (source["concurrency"], source["output_tokens"]) != (16, 1024):
        raise ValueError("Expected the qualified cold C16 and 1024-token matrix")
    if tuple(row["input_tokens"] for row in source["profiles"]) != LENGTHS:
        raise ValueError("Expected all four qualified context tiers")
    profiles = []
    for row in source["profiles"]:
        measured = row["measured"]
        candidate = measured["fused_sglang"]
        evaluations = {}
        for name in ("output_tps", *LATENCY):
            standalones = {framework: metric(measured[framework], name) for framework in STANDALONES}
            best = max(standalones.values()) if name == "output_tps" else min(standalones.values())
            fusion = metric(candidate, name)
            higher_is_better = name == "output_tps"
            target = best * 1.5 if higher_is_better else best / 1.5
            ratio = fusion / best if higher_is_better else best / fusion
            evaluations[name] = {
                "standalones": standalones,
                "best_standalone": best,
                "best_frameworks": [key for key, value in standalones.items() if value == best],
                "fusion_measured": fusion,
                "fusion_target": target,
                "fusion_performance_multiple": ratio,
                "passed": ratio >= 1.5,
            }
        profiles.append({"input_tokens": row["input_tokens"], "metrics": evaluations,
                         "all_metrics_passed": all(item["passed"] for item in evaluations.values())})
    return {
        "source_matrix_sha256": sha256(raw).hexdigest(),
        "concurrency": source["concurrency"],
        "output_tokens": source["output_tokens"],
        "scope": "Output TPS is maximized; TTFT and TPOT are minimized for each statistic. "
                 "Evaluate each tier separately. Image replacement requires rebuilding the qualified input matrix.",
        "profiles": profiles,
        "all_tiers_passed": all(row["all_metrics_passed"] for row in profiles),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.matrix.read_bytes()), indent=2))
