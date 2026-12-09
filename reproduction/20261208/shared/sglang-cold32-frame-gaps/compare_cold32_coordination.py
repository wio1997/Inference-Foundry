"""Compare the qualified fusion control and coordination run on frozen inputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median


def qualified_arm(accepted, quality, reader, loader):
    raw = accepted.read_bytes()
    rows, file_hash = reader(accepted, loader, 32768)
    validations = json.loads(raw)["phase_checks"]
    warm, formal = (
        next(item for item in validations if item["input_tokens"] == 32768 and item["phase"] == name)
        for name in ("warmup", "formal")
    )
    if (warm["successful"], warm["output_tokens"], warm["max_concurrency"]) != (16, 1024, 16):
        raise ValueError("Expected the qualified 16-request warmup")
    if warm["steady_activity"]["observed_activity"] or not warm["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("The warmup was not steady or used different inputs")
    assessment = {
        "accepted_sha256": file_hash,
        "details_sha256": formal["details_sha256"],
        "fixed_answer_sha256": hashlib.sha256(quality.read_bytes()).hexdigest(),
        "accepted_output_tps": formal["output_tokens_per_s"],
    }
    return rows, assessment


def summarize(control, candidate, measure, target):
    a, b = control, candidate
    if a.keys() != b.keys() or len(a) != 32:
        raise ValueError("Expected identical populations of 32 frozen inputs")
    baseline, treatment = [measure(list(rows.values()), target) for rows in (a, b)]
    off_order = sorted(a, key=lambda item: a[item][0])
    on_order = sorted(b, key=lambda item: b[item][0])
    a0, b0 = a[off_order[0]][0], b[on_order[0]][0]
    shared_first = set(off_order[:16]) & set(on_order[:16])
    paired = []
    for key in off_order:
        original, updated = a[key], b[key]
        paired.append({
            "input_sha256": key,
            "both_in_initial_wave": key in shared_first,
            "submit_delta_s": (updated[0] - b0) - (original[0] - a0),
            "ttft_delta_s": (updated[1] - updated[0]) - (original[1] - original[0]),
            "post_first_delta_s": (updated[-1] - updated[1]) - (original[-1] - original[1]),
            "end_delta_s": (updated[-1] - b0) - (original[-1] - a0),
        })

    def excess(gaps, threshold):
        return next(item for item in gaps["cap_replays"] if item["kept_seconds_per_global_gap"] == threshold)

    old, new = [excess(arm, 0.1) for arm in (baseline, treatment)]
    return {
        "control": baseline,
        "candidate": treatment,
        "candidate_minus_control_wall_s": treatment["formal_wall_seconds"] - baseline["formal_wall_seconds"],
        "candidate_tps_increase_percent": 100 * (
            treatment["formal_output_tps"] / baseline["formal_output_tps"] - 1
        ),
        "candidate_minus_control_mixed_silence_excess_over_100ms_s":
            new["removed_by_phase"]["mixed_seconds"] - old["removed_by_phase"]["mixed_seconds"],
        "candidate_minus_control_gap_count_over_100ms": new["global_gap_count"] - old["global_gap_count"],
        "same_initial_wave_count": len(shared_first),
        "median_paired_ttft_delta_s": median(item["ttft_delta_s"] for item in paired),
        "median_paired_post_first_delta_s": median(item["post_first_delta_s"] for item in paired),
        "requests": paired,
    }


def compare(args):
    reader = run_path(str(args.stream_reader))["formal"]
    loader = run_path(str(args.timeline_loader))["load_times"]
    measure = run_path(str(args.gap_tool))["measure"]
    base, base_receipt = qualified_arm(args.control, args.control_quality, reader, loader)
    new, new_receipt = qualified_arm(args.candidate, args.candidate_quality, reader, loader)
    if base_receipt["fixed_answer_sha256"] != new_receipt["fixed_answer_sha256"]:
        raise ValueError("The fixed answer or short positive control differs from the baseline")
    result = summarize(base, new, measure, args.target)
    for side, evidence in (("control", base_receipt), ("candidate", new_receipt)):
        actual = result[side]["formal_output_tps"]
        if not math.isclose(actual, evidence["accepted_output_tps"], abs_tol=0.001):
            raise ValueError(f"Recomputed output TPS differs from accepted {side}")
        result[side]["evidence"] = evidence
    result["scope"] = "Qualified same-host cold 32K formal client comparison. Gaps do not identify device rounds."
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "control_quality", "candidate", "candidate_quality", "stream_reader",
                "timeline_loader", "gap_tool"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--target", type=float, required=True)
    print(json.dumps(compare(parser.parse_args()), indent=2))
