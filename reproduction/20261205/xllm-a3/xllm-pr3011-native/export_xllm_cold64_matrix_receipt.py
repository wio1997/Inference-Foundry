"""Export the xLLM cold-64K warmup, formal and fixed-answer matrix evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from export_sglang_receipt import inspect_phase


def export(run, terminal, load_times):
    evidence = terminal.read_bytes()
    validation = json.loads(evidence)
    assert validation["controller_exit"] == 0
    assert len(validation["rank_evidence"]) == 16
    assert validation["ownership_counts"] and all(sample["task_pids"] == 16 and sample["foreign_processes"] == 0
                                                   for sample in validation["ownership_counts"])
    quality = validation["fixed_answer"]
    assert quality["all_match"] and quality["match_counts"] == {"cases": 16, "short_controls": 2}
    assert sha256((run / "fixed-answer-65536.json").read_bytes()).hexdigest() == quality["sha256"]
    root = run / "aisbench"
    phases = []
    for label in ("warmup", "formal"):
        raw = (root / f"{label}_65536_validated.json").read_bytes()
        receipt = json.loads(raw)
        assert validation["phases"][label]["sha256"] == sha256(raw).hexdigest()
        assert receipt["request"]["input_tokens"] == 65536 and receipt["request"]["phase"] == label
        assert receipt["steady_activity_passed"] and not receipt["changed_compile_artifacts"]
        assert receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
        phase = dict(receipt["request"], SQLite_timestamp_contract=receipt["timing"],
                     steady_activity={"observed_activity": False})
        row = inspect_phase(root, phase, load_times)
        row["accepted_request_receipt_sha256"] = sha256(raw).hexdigest()
        if label == "formal":
            names = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
            row["latency_ms"] = {key: receipt["aisbench"][key] for key in names}
            assert row["latency_ms"] == validation["phases"][label]["latencies_ms"]
        phases.append(row)
    return {"engine": "xllm", "terminal_audit_sha256": sha256(evidence).hexdigest(), "phases": phases,
            "fixed_answer_quality": [{"input_tokens": 65536, "fixed_answer_exact": 16,
                                      "short_positive_controls_exact": 2, "receipt_sha256": quality["sha256"]}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "terminal", "tools"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tools.resolve(strict=True)))
    from analyze_stream_timeline import load_times

    print(json.dumps(export(args.run.resolve(strict=True), args.terminal.resolve(strict=True), load_times),
                     indent=2, allow_nan=False))
