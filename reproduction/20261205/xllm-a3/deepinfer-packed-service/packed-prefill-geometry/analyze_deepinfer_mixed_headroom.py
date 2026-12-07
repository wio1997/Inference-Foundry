"""Compare retained DeepInfer post-first spans to the four-proposal vLLM reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def compare(timing_path, reference_path):
    timing_raw, reference_raw = timing_path.read_bytes(), reference_path.read_bytes()
    timing, reference = json.loads(timing_raw), json.loads(reference_raw)
    if not reference["full4_verified"]:
        raise ValueError("Expected the qualified four-tier vLLM reference")
    metrics = {phase["input_tokens"]: phase for phase in reference["formal_metrics"]}
    result = []
    for phase in timing["phases"]:
        length = phase["input_tokens"]
        actual, target = phase["deepinfer"], metrics[length]
        if (target["successful_requests"], target["output_tokens"], target["configured_concurrency"]) != (32, 1024, 16):
            raise ValueError(f"Unexpected reference request contract for {length}")
        lower_bound = actual["unchanged_post_first_span_wall_lower_bound_s"]
        target_wall = target["duration_s"]
        mixed = actual["wall_by_client_state_s"]["mixed"]
        result.append({
            "input_tokens": length,
            "deepinfer_output_tps": actual["output_tps"],
            "vllm_4proposal_output_tps": target["aggregate_output_tokens_per_s"],
            "deepinfer_mixed_fraction": mixed / actual["duration_s"],
            "reference_wall_s": target_wall,
            "unchanged_post_first_lower_bound_s": lower_bound,
            "wall_gap_even_if_first_tokens_available_s": max(0.0, lower_bound - target_wall),
            "required_lower_bound_reduction_fraction": max(0.0, 1 - target_wall / lower_bound),
        })
    return {
        "scope": "A C16 lower bound with the measured post-first spans unchanged. Shorter prefill can still shorten those spans when it reduces interference.",
        "timing_sha256": sha256(timing_raw).hexdigest(),
        "reference_sha256": sha256(reference_raw).hexdigest(),
        "tiers": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.timing, args.reference), indent=2))
