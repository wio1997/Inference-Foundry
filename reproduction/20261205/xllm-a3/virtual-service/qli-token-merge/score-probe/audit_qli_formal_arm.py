"""Recompute one 256K AISBench arm from the accepted input and raw client clocks."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from analyze_stream_timeline import load_times
from compare_cold_client_windows import summarize
from export_sglang_receipt import inspect_phase


def audit(arm):
    if (arm / "benchmark.exit").read_text().strip() != "0":
        raise ValueError("The arm benchmark has not completed successfully")
    runtime = Path((arm / "runtime.path").read_text().strip()).resolve(strict=True)
    if runtime != (arm / "runtime").resolve(strict=True):
        raise ValueError("Unexpected arm runtime directory")
    receipt, = (runtime / "results/sglang").glob("*/accepted_phases.json")
    raw = receipt.read_bytes()
    accepted = json.loads(raw)
    if accepted["engine"] != "sglang":
        raise ValueError("Expected a SGLang arm")
    warm, formal = accepted["phase_checks"]
    if (warm["phase"], formal["phase"]) != ("warmup", "formal"):
        raise ValueError("Unexpected benchmark phase order")
    if warm["input_tokens"] != 262144 or formal["input_tokens"] != 262144:
        raise ValueError("The arm does not use the fixed 256K workload")
    metrics, = accepted["formal_metrics"]
    warm_timing = inspect_phase(receipt.parent, warm, load_times)
    formal_timing = inspect_phase(receipt.parent, formal, load_times)
    if not isclose(metrics["aggregate_output_tokens_per_s"],
                   formal_timing["output_tokens_per_s"], abs_tol=0.001):
        raise ValueError("The formal throughput differs from the raw client clocks")
    return {
        "arm": arm.name,
        "run_id": accepted["run_id"],
        "accepted_sha256": sha256(raw).hexdigest(),
        "formal_metrics": metrics,
        "warmup": summarize(warm_timing),
        "formal": summarize(formal_timing),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    result = audit(parser.parse_args().arm.resolve(strict=True))
    print(json.dumps(result, indent=2))
