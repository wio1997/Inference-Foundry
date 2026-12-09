"""Compare matched outputs and sampled decode work in a qualified cold 32K pair."""

import argparse
import json
from pathlib import Path
from runpy import run_path
from statistics import median

from audit_cann93_cold32_stream_tail import formal, stream_stats
from audit_cann93_decode_samples import audit


def read_arm(run, accepted, load_times):
    predictions = {}
    streams, digest = formal(accepted, load_times, predictions=predictions)
    if any(not isinstance(text, str) for text in predictions.values()):
        raise ValueError("Expected plain generated text for both AISBench arms")
    return {
        "streams": streams,
        "predictions": predictions,
        "accepted_sha256": digest,
        "decode_samples": audit(run, accepted.with_name("phase_boundaries.jsonl"), 32768),
    }


def common_prefix(first, second):
    return next((i for i, (a, b) in enumerate(zip(first, second)) if a != b),
                min(len(first), len(second)))


def compare(routed, routed_accepted, shared, shared_accepted, timeline):
    load_times = run_path(str(timeline))["load_times"]
    arms = {
        "routed": read_arm(routed, routed_accepted, load_times),
        "shared": read_arm(shared, shared_accepted, load_times),
    }
    reference, candidate = arms.values()
    inputs = reference["streams"].keys()
    if inputs != candidate["streams"].keys():
        raise ValueError("The qualified arms do not have the same prompt bytes")
    differences = []
    elapsed_changes = []
    frame_changes = []
    for key in inputs:
        a, b = reference["predictions"][key], candidate["predictions"][key]
        if a != b:
            differences.append(common_prefix(a, b))
        r, s = reference["streams"][key], candidate["streams"][key]
        elapsed_changes.append((s[-1] - s[1]) - (r[-1] - r[1]))
        frame_changes.append(len(s) - len(r))
    tails = {}
    for label, arm in arms.items():
        key = max(inputs, key=lambda prompt: arm["streams"][prompt][-1])
        tails[label] = {
            "input_sha256": key,
            "both_arms": {
                name: stream_stats(other["streams"][key], min(t[0] for t in other["streams"].values()))
                for name, other in arms.items()
            },
        }
    return {
        "matching_inputs": len(inputs),
        "matching_outputs": len(inputs) - len(differences),
        "different_output_common_prefix_chars_min_median_max": [
            min(differences), median(differences), max(differences)
        ] if differences else None,
        "post_first_s_delta_shared_minus_routed": {
            "median": median(elapsed_changes), "min": min(elapsed_changes),
            "max": max(elapsed_changes), "faster": sum(delta < 0 for delta in elapsed_changes),
        },
        "client_sse_frame_count_change_median": median(frame_changes),
        "tails": tails,
        "evidence": {
            name: {"accepted_sha256": arm["accepted_sha256"], "decode_samples": arm["decode_samples"]}
            for name, arm in arms.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routed", "routed_accepted", "shared", "shared_accepted", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.routed, args.routed_accepted, args.shared, args.shared_accepted, args.timeline), indent=2))
