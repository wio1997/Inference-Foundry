"""Audit the steady formal segment of a campaign excluded at warmup."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys


def audit(run, receipt_tools, timing_tools, client_window_script, profile):
    sys.path.insert(0, str(receipt_tools.resolve(strict=True)))
    from export_sglang_receipt import inspect_phase
    load_times = run_path(str(timing_tools / "analyze_stream_timeline.py"))["load_times"]
    summarize_client_windows = run_path(str(client_window_script))["summarize"]
    bench = (run / "aisbench").resolve(strict=True)
    raw_warmup, raw_formal = [
        (bench / f"{phase}_{profile}_validated.json").read_bytes() for phase in ("warmup", "formal")
    ]
    warmup, formal = json.loads(raw_warmup), json.loads(raw_formal)
    if warmup["steady_activity_passed"] or not formal["steady_activity_passed"]:
        raise ValueError("Expected a compile-affected warmup followed by a steady formal window")
    phase = dict(formal["request"], SQLite_timestamp_contract=formal["timing"],
                 steady_activity={"observed_activity": False})
    phase_evidence = inspect_phase(bench, phase, load_times)
    check = json.loads((bench / "measurement_scope.json").read_bytes())
    if check["engine"] != "deepinfer" or phase_evidence["input_tokens"] != profile:
        raise ValueError("Unexpected measured presentation")
    return {
        "scope": "Actual validated formal-window identity and clocks with a rejected warmup. Diagnostic only.",
        "warmup_validation_sha256": sha256(raw_warmup).hexdigest(),
        "formal_validation_sha256": sha256(raw_formal).hexdigest(),
        "warmup_changed_compile_files": len(warmup["changed_compile_artifacts"]),
        "formal_metrics": formal["aisbench"],
        "phase": phase_evidence,
        "client_windows": summarize_client_windows(phase_evidence),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "receipt_tools", "timing_tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("client_window_script", type=Path)
    parser.add_argument("--profile", type=int, default=262144)
    args = parser.parse_args()
    print(json.dumps(audit(
        args.run, args.receipt_tools, args.timing_tools, args.client_window_script, args.profile
    ), indent=2))
