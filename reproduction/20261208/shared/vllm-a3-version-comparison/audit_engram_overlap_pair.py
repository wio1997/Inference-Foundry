"""Pair the fixed vLLM 0.34 cold 32K Engram stream toggle against its original run."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import sys


LENGTH = 32768
RUNTIME = Path("arm/foundry-runs/spec4/runtime")


def audit(control, trial):
    assert (control / "comparison.exit").read_text().strip() == "0"
    assert (trial / "arm/reference.exit").read_text().strip() == "0"
    contract = json.loads((trial / "arm/preflight.json").read_bytes())
    assert contract["only_serving_option_change"] == {"multistream_engram_overlap": [True, False]}
    baseline, = (control / RUNTIME / "results/vllm").glob("*/accepted_phases.json")
    candidate, = (trial / RUNTIME / "results/vllm").glob("*/accepted_phases.json")
    baseline_metrics = {row["input_tokens"]: row for row in json.loads(baseline.read_bytes())["formal_metrics"]}
    actual = json.loads(candidate.read_bytes())
    assert actual["engine"] == "vllm" and actual["formal_metrics"][0]["input_tokens"] == LENGTH
    assert len(actual["formal_metrics"]) == 1 and len(actual["phase_checks"]) == 2
    runtime = trial / RUNTIME
    sys.path.insert(0, str(runtime))
    from analyze_aisbench_results import analyze
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    for phase, count in (("warmup", 16), ("formal", 32)):
        expected, = (r for r in actual["phase_checks"]
                     if (r["input_tokens"], r["phase"]) == (LENGTH, phase))
        raw, = (candidate.parent / f"{phase}_{LENGTH}").rglob("*_details.jsonl")
        checked = validate_request_phase(runtime, candidate.parent, raw, phase, LENGTH, count)
        assert checked["details_sha256"] == expected["details_sha256"]
        assert verify_phase(runtime, candidate.parent, raw, phase, LENGTH) == expected["SQLite_timestamp_contract"]
        assert not expected["steady_activity"]["observed_activity"]
    observed = analyze(candidate.parent, LENGTH)
    assert observed == actual["formal_metrics"][0]
    row, = run_path(str(control / "compare_vllm_image_stream_phases.py"))["compare"](
        baseline, candidate, control / "audit_cann93_cold32_stream_tail.py",
        runtime / "analyze_stream_timeline.py", [LENGTH]
    )["profiles"]
    for suffix in ("receipt_sha256", "client_phase_s"):
        row[f"aux_stream_{suffix}"] = row.pop(f"vllm_032_{suffix}")
        row[f"main_stream_{suffix}"] = row.pop(f"vllm_034_{suffix}")
    row["aux_stream_metrics"] = baseline_metrics[LENGTH]
    row["main_stream_metrics"] = observed
    row["same_serving_contract"] = contract
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
