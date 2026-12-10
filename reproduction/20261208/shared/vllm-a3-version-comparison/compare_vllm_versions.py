"""Verify the raw 0.34 four-tier output and compare it with the same-host 0.32 run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


LENGTHS = (32768, 65536, 131072, 262144)
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
FROZEN = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"


def compare(job, reference, completed=False):
    if not completed:
        assert (job / "comparison.exit").read_text().strip() == "0"
    runtime = job / "arm/foundry-runs/spec4/runtime"
    assert sha256((runtime / "datasets/manifest.json").read_bytes()).hexdigest() == FROZEN
    sys.path.insert(0, str(runtime))
    from analyze_aisbench_results import analyze
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    report, = (runtime / "results/vllm").glob("*/accepted_phases.json")
    new_raw = report.read_bytes()
    current = json.loads(new_raw)
    old_raw = reference.read_bytes()
    control = json.loads(old_raw)
    assert current["engine"] == control["engine"] == "vllm"
    assert control["full4_verified"]
    claims = current["formal_metrics"]
    lengths = tuple(row["input_tokens"] for row in claims)
    assert lengths and lengths == LENGTHS[:len(lengths)]
    if not completed:
        assert current["full4_verified"] and lengths == LENGTHS and len(current["phase_checks"]) == 8
    old = {row["input_tokens"]: row for row in control["formal_metrics"]}
    assert tuple(sorted(old)) == LENGTHS
    for length, phase, count in ((n, phase, count) for n in lengths
                                 for phase, count in (("warmup", 16), ("formal", 32))):
        expected, = (row for row in current["phase_checks"]
                     if (row["input_tokens"], row["phase"]) == (length, phase))
        assert not expected["steady_activity"]["observed_activity"]
        raw, = (report.parent / f"{phase}_{length}").rglob("*_details.jsonl")
        check = validate_request_phase(runtime, report.parent, raw, phase, length, count)
        assert check["details_sha256"] == expected["details_sha256"]
        assert verify_phase(runtime, report.parent, raw, phase, length) == expected["SQLite_timestamp_contract"]
    profiles = []
    for length, claim in zip(lengths, claims):
        measured = analyze(report.parent, length)
        assert measured == claim
        before = {key: old[length][key] for key in METRICS}
        after = {key: measured[key] for key in METRICS}
        profiles.append({
            "input_tokens": length,
            "vllm_032": before,
            "vllm_034": after,
            "relative_change_percent": {key: 100 * (after[key] / before[key] - 1) for key in METRICS},
        })
    return {"scope": "Same 910C host and fixed four-proposal recipe. Compare with the historical "
                     "same-host qualified 0.32 run; verify the independent project-selected matrix before replacing.",
            "vllm_032_receipt_sha256": sha256(old_raw).hexdigest(),
            "vllm_034_receipt_sha256": sha256(new_raw).hexdigest(),
            "raw_request_phases_verified": 2 * len(lengths),
            "eight_raw_request_phases_verified": lengths == LENGTHS,
            "profiles": profiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("job", "reference"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--completed", action="store_true", help="Audit already accepted tiers of an in-progress run")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
