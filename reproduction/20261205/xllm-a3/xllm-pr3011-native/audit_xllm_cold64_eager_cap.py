"""Independently recompute cold 64K throughput, latency and output checks."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from runpy import run_path
import shlex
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


def audit(run, reference_tools, receipt_tool, reference, kv_bytes, eager_rows):
    load_times = run_path(str(reference_tools / "analyze_stream_timeline.py"))["load_times"]
    inspect_phase = run_path(str(receipt_tool))["inspect_phase"]
    root = run.resolve(strict=True) / "aisbench"
    phases = []
    for phase in ("warmup", "formal"):
        path = root / f"{phase}_65536_validated.json"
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

    raw = (root.parent / "fixed-answer-65536.json").read_bytes()
    quality = json.loads(raw)
    cases, controls = quality["cases"], quality["short_controls"]
    if (quality["input_tokens"], len(cases), len(controls)) != (65536, 16, 2):
        raise ValueError("The quality workload differs")
    if not all(item["exact_rendered_answer"] for item in cases + controls):
        raise ValueError("A fixed answer differs")
    raw_ownership = (root / "ownership.jsonl").read_bytes()
    ownership = [json.loads(line) for line in raw_ownership.splitlines()]
    if not ownership or any((row["task_pids"], row["foreign_processes"]) != (16, 0) for row in ownership):
        raise ValueError("The device ownership checks failed")
    raw_draft = (run / "draft-verification.json").read_bytes()
    draft = json.loads(raw_draft)
    assert draft["target_graph_replay_ranks"] == draft["draft_graph_replay_ranks"] == 16
    assert draft["proposed_tokens"] == 4 * draft["verified_rounds"] > 0
    for rank in range(16):
        args = shlex.split((run / f"rank-{rank}.argv").read_text())
        assert f"--max_cache_size={kv_bytes}" in args and "--num_speculative_tokens=4" in args
    witnessed = []
    for rank in range(16):
        log = (run / f"rank-{rank}.log").read_bytes()
        entries = re.findall(rb"TASK18_EAGER_MEGA_MOE dispatch_rows=(\d+) call_rows=(\d+) capacity=(\d+)", log)
        for dispatch, call, cap in entries:
            assert int(cap) == eager_rows and int(call) == min(int(dispatch), eager_rows)
            witnessed.append(rank)
    assert witnessed
    formal["latency_ms"] = {key: round(value, 1) for key, value in latency.items()}
    prior = json.loads(reference.read_bytes())
    assert prior["input_tokens"] == 65536 and prior["engine"] == "vllm-ascend-0.34.0rc1-a3"
    ours = {"aggregate_output_tokens_per_s": formal["output_tokens_per_s"], **latency}
    difference = {k: (ours[k] / prior["metrics"][k] - 1) * 100 for k in ours}
    return {
        "engine": "xllm",
        "scope": "910C ARM64 cold 64K with a bounded eager MegaMoE dispatch.",
        "kv_bytes_per_rank": kv_bytes,
        "eager_megamoe_rows": eager_rows,
        "eager_megamoe_witness_ranks": sorted(set(witnessed)),
        "phases": phases,
        "draft_smoke_sha256": sha256(raw_draft).hexdigest(),
        "same_host_reference": prior,
        "percent_difference_vs_vllm": difference,
        "fixed_answer_quality": [{"input_tokens": 65536, "fixed_answer_exact": 16,
                                  "short_positive_controls_exact": 2, "receipt_sha256": sha256(raw).hexdigest()}],
        "device_ownership": {"samples": len(ownership), "task_pids": 16, "foreign_pids": 0,
                             "sha256": sha256(raw_ownership).hexdigest()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference_tools", type=Path)
    parser.add_argument("receipt_tool", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--kv-bytes", type=int, choices=(6442450944, 5905580032), default=6442450944)
    parser.add_argument("--eager-rows", type=int, choices=(1024, 2048), default=2048)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.reference_tools, args.receipt_tool, args.reference, args.kv_bytes, args.eager_rows), indent=2))
