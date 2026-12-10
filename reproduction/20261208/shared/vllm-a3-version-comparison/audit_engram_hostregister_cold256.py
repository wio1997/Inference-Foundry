"""Check the one-variable VMM and registered Engram comparison on the same 0.34 image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import sys


PROFILE = 262144


def arm_paths(arm, backend):
    result, = (arm / "foundry-runs/spec4/runtime/results/vllm").glob("*/accepted_phases.json")
    log = Path((arm / "actual-reference.path").read_text().strip()) / "server.log"
    signature = re.compile(r"^\(Worker_DP\d+_TP\d+_EP(\d+) pid=\d+\).*"
                           + re.escape(f"Engram table offloaded to {backend} host memory:"))
    ranks = {int(match[1]) for line in log.read_text(errors="replace").splitlines()
             if (match := signature.search(line))}
    assert ranks == set(range(16))
    return result, sha256(log.read_bytes()).hexdigest()


def audit(control, trial, completed=False):
    if not completed:
        assert (trial / "trial.exit").read_text().strip() == "0"
    baseline, baseline_log = arm_paths(control / "arm", "VMM-mapped")
    candidate, candidate_log = arm_paths(trial / "arm", "registered")
    runtime = trial / "arm/foundry-runs/spec4/runtime"
    sys.path.insert(0, str(runtime))
    from analyze_aisbench_results import analyze
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    receipt = json.loads(candidate.read_bytes())
    claims = {row["input_tokens"]: row for row in receipt["formal_metrics"]}
    profiles = sorted(claims)
    assert profiles
    if not completed:
        assert PROFILE in profiles
    baseline_metrics = {row["input_tokens"]: row
                        for row in json.loads(baseline.read_bytes())["formal_metrics"]}
    for length in profiles:
        for phase, count in (("warmup", 16), ("formal", 32)):
            expected, = (item for item in receipt["phase_checks"]
                         if (item["input_tokens"], item["phase"]) == (length, phase))
            raw, = (candidate.parent / f"{phase}_{length}").rglob("*_details.jsonl")
            observed = validate_request_phase(runtime, candidate.parent, raw, phase, length, count)
            assert observed["details_sha256"] == expected["details_sha256"]
            assert verify_phase(runtime, candidate.parent, raw, phase, length) == expected["SQLite_timestamp_contract"]
            assert not expected["steady_activity"]["observed_activity"]
        assert analyze(candidate.parent, length) == claims[length]
    paired = run_path(str(control / "compare_vllm_image_stream_phases.py"))["compare"](
        baseline, candidate, control / "audit_cann93_cold32_stream_tail.py",
        runtime / "analyze_stream_timeline.py", profiles
    )["profiles"]
    for row in paired:
        length = row["input_tokens"]
        for suffix in ("receipt_sha256", "client_phase_s"):
            row[f"vmm_{suffix}"] = row.pop(f"vllm_032_{suffix}")
            row[f"registered_{suffix}"] = row.pop(f"vllm_034_{suffix}")
        row["vmm_metrics"] = baseline_metrics[length]
        row["registered_metrics"] = claims[length]
    return {"scope": "Diagnostic single-variable host memory backend comparison using vLLM Ascend 0.34.0rc1 on one 910C.",
            "profiles": paired,
            "vmm_server_log_sha256": baseline_log, "registered_server_log_sha256": candidate_log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--completed", action="store_true", help="Audit qualified tiers while the run is in progress")
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
