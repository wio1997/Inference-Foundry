"""Independently compare the two same-host cold-128K Packed Prefill arms."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

PROFILE = 131072


def get_arm(run, qualification, readers):
    native = run / "aisbench/formal_131072_validated.json"
    data = native.read_bytes()
    envelope = json.loads(data)
    observed = envelope["request"]
    contract = (PROFILE, "formal", 32, 1024, 16)
    measured = (observed["input_tokens"], observed["phase"], observed["successful"],
                observed["output_tokens"], observed["max_concurrency"])
    if measured != contract or not (
        envelope["steady_activity_passed"] and observed["exact_actual_inputs_match_shared_dataset"]
    ):
        raise ValueError("Unqualified client scope")

    audit = qualification.read_bytes()
    summary = json.loads(audit)
    phase = next(p for p in summary["phases"] if p["input_tokens"] == PROFILE and p["phase"] == "formal")
    if phase["accepted_request_receipt_sha256"] != sha256(data).hexdigest():
        raise ValueError("Qualification is not bound to the formal phase")
    warm = next(p for p in summary["phases"] if p["input_tokens"] == PROFILE and p["phase"] == "warmup")
    if (warm["valid_requests"], warm["output_tokens_per_request"], warm["peak_client_concurrency"]) != (16, 1024, 16):
        raise ValueError("Warmup is not the qualified 16-request cold128K contract")
    if warm["steady_activity"]["observed_activity"] or phase["steady_activity"]["observed_activity"]:
        raise ValueError("Unexpected compiler activity in an accepted phase")
    quality = summary["fixed_answer_quality"]
    if len(quality) != 1 or (quality[0]["fixed_answer_exact"], quality[0]["short_positive_controls_exact"]) != (16, 2):
        raise ValueError("Unexpected fixed-answer qualification")

    streams = readers["read_streams"](run / "aisbench", observed, readers["load_times"])
    gaps = readers["measure"](list(streams.values()), 131.04878132210175)
    if not math.isclose(gaps["formal_output_tps"], phase["output_tokens_per_s"], abs_tol=0.001):
        raise ValueError("Timing does not reproduce the independently qualified TPS")
    return streams, {
        "formal": phase,
        "fixed_answer_quality": quality,
        "qualification_sha256": sha256(audit).hexdigest(),
        "global_gaps": gaps,
    }


def compare(control, candidate, control_receipt, candidate_receipt, stream_tools, timeline, gap_tools):
    readers = {"read_streams": run_path(str(stream_tools))["read_streams"],
               "load_times": run_path(str(timeline))["load_times"],
               "measure": run_path(str(gap_tools))["measure"]}
    a, control_observations = get_arm(control, control_receipt, readers)
    b, candidate_observations = get_arm(candidate, candidate_receipt, readers)
    if a.keys() != b.keys() or len(a) != 32:
        raise ValueError("The arms do not contain the same 32 frozen inputs")
    if control_observations["fixed_answer_quality"] != candidate_observations["fixed_answer_quality"]:
        raise ValueError("Fixed answers and short control digests differ")
    first_a = sorted(a, key=lambda k: a[k][0])
    first_b = sorted(b, key=lambda k: b[k][0])
    first_shared = set(first_a[:16]) & set(first_b[:16])
    a0, b0 = a[first_a[0]][0], b[first_b[0]][0]
    paired = []
    for key in first_a:
        u, v = a[key], b[key]
        paired.append({
            "input_sha256": key,
            "both_in_initial_wave": key in first_shared,
            "prefill_fused_minus_baseline_submit_s": (v[0] - b0) - (u[0] - a0),
            "prefill_fused_minus_baseline_ttft_s": (v[1] - v[0]) - (u[1] - u[0]),
            "prefill_fused_minus_baseline_post_first_s": (v[-1] - v[1]) - (u[-1] - u[1]),
            "prefill_fused_minus_baseline_completion_s": (v[-1] - b0) - (u[-1] - a0),
        })
    start_wave = [row["prefill_fused_minus_baseline_ttft_s"] for row in paired if row["both_in_initial_wave"]]
    control_tps = control_observations["formal"]["output_tokens_per_s"]
    candidate_tps = candidate_observations["formal"]["output_tokens_per_s"]
    return {
        "scope": "DeepInfer cold128K on one primary 910C host. The two phases bind accepted raw AISBench details and SQLite with matching inputs, fixed answers and cold measurement conditions.",
        "control": control_observations,
        "candidate": candidate_observations,
        "same_initial_wave_count": len(first_shared),
        "same_initial_wave_median_ttft_delta_s": median(start_wave) if start_wave else None,
        "candidate_tps_increase_percent": 100 * (candidate_tps / control_tps - 1),
        "candidate_minus_vllm_tps": candidate_tps - 131.04878132210175,
        "requests": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "control_receipt", "candidate_receipt",
                 "stream_tools", "timeline", "gap_tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
