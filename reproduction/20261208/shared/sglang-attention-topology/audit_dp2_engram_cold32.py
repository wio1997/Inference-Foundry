"""Recompute cold-32K client metrics and validate the DP2 Engram run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def audit(job):
    assert (job / "trial.exit").read_text().strip() == "0"
    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(job.resolve(strict=True))
    assert (stage / "formal.exit").read_text().strip() == "0"
    runtime = stage / "runtime"
    sys.path.insert(0, str(runtime))
    from analyze_aisbench_results import analyze
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    result, = (runtime / "results/sglang").glob("*/accepted_phases.json")
    receipt = json.loads(result.read_bytes())
    assert receipt["engine"] == "sglang"
    assert len(receipt["formal_metrics"]) == 1 and len(receipt["phase_checks"]) == 2
    for phase, count in (("warmup", 16), ("formal", 32)):
        claimed, = (r for r in receipt["phase_checks"] if (r["input_tokens"], r["phase"]) == (32768, phase))
        raw, = (result.parent / f"{phase}_32768").rglob("*_details.jsonl")
        actual = validate_request_phase(runtime, result.parent, raw, phase, 32768, count)
        assert actual["details_sha256"] == claimed["details_sha256"]
        assert verify_phase(runtime, result.parent, raw, phase, 32768) == claimed["SQLite_timestamp_contract"]
        assert not claimed["steady_activity"]["observed_activity"]
    metrics = analyze(result.parent, 32768)
    assert [metrics] == receipt["formal_metrics"]
    parity_path = result.parent / "actual_qli_warmup_pass.json"
    parity = json.loads(parity_path.read_bytes())
    assert parity["passed"] and {x["tp_rank"] for x in parity["workers"]} == set(range(16))
    assert all(w["ratios"] and all(v["rows"] == 16384 and v["indices_exact"] and v["lengths_checked"]
                                 for v in w["ratios"].values()) for w in parity["workers"])
    quality_path = stage / "fixed-answer-32768.json"
    quality = json.loads(quality_path.read_bytes())
    assert quality["input_tokens"] == 32768
    assert len(quality["cases"]) == 16 and len(quality["short_controls"]) == 2
    assert all(r["exact_rendered_answer"] for group in ("cases", "short_controls") for r in quality[group])
    launch = json.loads((job / "engram-launch-review.json").read_bytes())
    assert launch["env_contrast"] == {"SGLANG_NPU_ENGRAM_GATE_CHUNK_ROWS": [1024, 512]}
    assert launch["candidate_launch_sha256"] == sha256((stage / "launch.sh").read_bytes()).hexdigest()
    return {
        "scope": "One 910C host, cold 32K, TP8 × DP2 attention and EP16, Engram gate chunk 512.",
        "launch": launch,
        "metrics": metrics,
        "accepted_phases_sha256": sha256(result.read_bytes()).hexdigest(),
        "qli_warmup_parity_sha256": sha256(parity_path.read_bytes()).hexdigest(),
        "qli_verified_ranks": 16,
        "fixed_answer_sha256": sha256(quality_path.read_bytes()).hexdigest(),
        "fixed_answer_exact": 16,
        "short_positive_controls_exact": 2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(parser.parse_args().job), indent=2))
