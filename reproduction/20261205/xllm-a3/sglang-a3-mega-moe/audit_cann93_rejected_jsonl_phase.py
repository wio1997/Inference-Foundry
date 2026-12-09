"""Recompute request and timing evidence without emitting a qualified benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def audit(task_runtime, run, tools, length):
    sys.path.insert(0, str(tools.resolve(strict=True)))
    from analyze_aisbench_results import analyze
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    accepted = json.loads((run / "accepted_phases.json").read_bytes())
    phases = {(row["input_tokens"], row["phase"]) for row in accepted["phase_checks"]}
    if (length, "warmup") not in phases or (length, "formal") in phases:
        raise ValueError("Expected the retained accepted warmup and rejected formal window")
    detail, = (run / f"formal_{length}").rglob("*_details.jsonl")
    raw = detail.read_bytes()
    check = validate_request_phase(task_runtime, run, detail, "formal", length, 32)
    timing = verify_phase(task_runtime, run, detail, "formal", length)
    metrics = analyze(run, length)
    ownership_raw = (run / "ownership.jsonl").read_bytes()
    ownership = [json.loads(line) for line in ownership_raw.split(b"\n") if line.strip()]
    samples = [event for event in ownership if event["tag"].startswith(f"{length}_formal_")]
    if not samples or any(event["foreign"] for event in samples):
        raise ValueError("Formal ownership evidence is incomplete or contains foreign processes")
    return {
        "scope": "Retained client records, clocks, workload, and aggregate metrics. This audit does not recreate missing device gates.",
        "formal_qualification": "rejected",
        "details_sha256": sha256(raw).hexdigest(),
        "original_LF_records": sum(bool(line.strip()) for line in raw.split(b"\n")),
        "original_splitlines_fragments": len(raw.decode().splitlines()),
        "U+2028_occurrences": raw.count("\u2028".encode()),
        "requests": check,
        "sqlite_timing": timing,
        "metrics": metrics,
        "ownership": {
            "formal_samples": len(samples),
            "foreign_processes": sum(len(event["foreign"]) for event in samples),
            "sha256": sha256(ownership_raw).hexdigest(),
        },
        "terminal_steady_activity_receipt_present": (run / f"{length}_formal_steady_activity.json").is_file(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_runtime", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("tools", type=Path)
    parser.add_argument("--input-tokens", type=int, default=32768)
    args = parser.parse_args()
    print(json.dumps(audit(args.task_runtime, args.run, args.tools, args.input_tokens), indent=2))
