"""Independently recompute cold 256K throughput, latency and output checks."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
import statistics


def summarize_latency(timestamps):
    ttft = [(row["first_token"] - row["start"]) * 1000 for row in timestamps]
    tpot = [(row["end"] - row["first_token"]) * 1000 / 1023 for row in timestamps]
    return {
        f"{name}_{metric}_ms": value
        for name, samples in (("ttft", ttft), ("tpot", tpot))
        for metric, value in (
            ("mean", statistics.mean(samples)),
            ("p99", statistics.quantiles(samples, n=100, method="inclusive")[-1]),
        )
    }


def audit(run, reference_tools, receipt_tool):
    load_times = run_path(str(reference_tools / "analyze_stream_timeline.py"))["load_times"]
    inspect_phase = run_path(str(receipt_tool))["inspect_phase"]
    root = run.resolve(strict=True) / "aisbench"
    phases = []
    for phase in ("warmup", "formal"):
        path = root / f"{phase}_262144_validated.json"
        raw = path.read_bytes()
        saved = json.loads(raw)
        request = saved["request"]
        if not (saved["steady_activity_passed"] and not saved["compile_markers"]
                and not saved["changed_compile_artifacts"]
                and saved["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
            raise ValueError(f"The {phase} window was not cold and steady")
        inspection = inspect_phase(root, {**request, "steady_activity": {"observed_activity": False},
                                          "SQLite_timestamp_contract": saved["timing"]}, load_times)
        inspection["accepted_request_receipt_sha256"] = sha256(raw).hexdigest()
        phases.append(inspection)

    formal = phases[-1]
    latency = summarize_latency(formal["timestamps_s"])
    report_name, = (name for name in formal["source_sha256"] if name.endswith(".csv"))
    with (root / report_name).open(newline="") as stream:
        rows = {row["Performance Parameters"]: row for row in csv.DictReader(stream)}
    for metric in ("ttft", "tpot"):
        for summary, column in (("mean", "Average"), ("p99", "P99")):
            units, suffix = rows[metric.upper()][column].split()
            if suffix != "ms" or not math.isclose(float(units), latency[f"{metric}_{summary}_ms"], abs_tol=.051):
                raise ValueError(f"The reported {metric} {summary} differs from SQLite")

    raw = (root.parent / "fixed-answer-262144.json").read_bytes()
    quality = json.loads(raw)
    cases, controls = quality["cases"], quality["short_controls"]
    if (quality["input_tokens"], len(cases), len(controls)) != (262144, 16, 2):
        raise ValueError("The quality workload differs")
    if not all(item["exact_rendered_answer"] for item in cases + controls):
        raise ValueError("A fixed answer differs")
    raw_ownership = (root / "ownership.jsonl").read_bytes()
    ownership = [json.loads(line) for line in raw_ownership.splitlines()]
    if not ownership or any((row["task_pids"], row["foreign_processes"]) != (16, 0) for row in ownership):
        raise ValueError("The device ownership checks failed")
    formal["latency_ms"] = {key: round(value, 1) for key, value in latency.items()}
    return {
        "engine": "xllm",
        "scope": "Same-host 910C ARM64 cold 256K with 5.5 GiB KV and exclusive Decode opportunity.",
        "phases": phases,
        "fixed_answer_quality": [{"input_tokens": 262144, "fixed_answer_exact": 16,
                                  "short_positive_controls_exact": 2, "receipt_sha256": sha256(raw).hexdigest()}],
        "device_ownership": {"samples": len(ownership), "task_pids": 16, "foreign_pids": 0,
                             "sha256": sha256(raw_ownership).hexdigest()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference_tools", type=Path)
    parser.add_argument("receipt_tool", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.reference_tools, args.receipt_tool), indent=2))
