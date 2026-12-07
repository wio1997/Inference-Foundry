"""Recompute the cold 32K two-provider comparison from accepted SQLite phases."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from compare_cold_client_windows import summarize
from export_sglang_receipt import inspect_phase


def read(path):
    return json.loads(path.read_bytes())


def audit(stage, reference_tools):
    sys.path.insert(0, str(reference_tools))
    from analyze_stream_timeline import load_times

    if (stage / "pair.exit").read_text().strip() != "0":
        raise ValueError("The model comparison has not completed")
    launch = read(stage / "launch-preflight.json")
    if not launch["matched_launch_except_provider"]:
        raise ValueError("The provider is the intended execution difference")
    results = {}
    for split in (22, 5):
        part = stage / f"split-{split}"
        mapped = read(part / "provider-mapped.json")
        configured = launch["variants"][str(split)]
        if (mapped["mapped_processes"] != 16 or mapped["device_objects"] != configured["provider_device_objects"]
                or mapped["provider_sha256"] != configured["provider_library_sha256"]):
            raise ValueError(f"Provider identity is incomplete in split {split}")
        runtime = Path((part / "runtime.path").read_text().strip())
        receipt, = (runtime / "results/sglang").glob("*/accepted_phases.json")
        accepted = read(receipt)
        metrics, = accepted["formal_metrics"]
        if accepted["engine"] != "sglang" or metrics["input_tokens"] != 32768:
            raise ValueError(f"Unexpected profile in split {split}")
        checks = accepted["phase_checks"]
        if {(phase["phase"], phase["input_tokens"]) for phase in checks} != {("warmup", 32768), ("formal", 32768)}:
            raise ValueError("The 32K phase receipts are incomplete")
        audited = [inspect_phase(receipt.parent, phase, load_times) for phase in checks]
        audited_formal, = (phase for phase in audited if phase["phase"] == "formal")
        client_summary = summarize(audited_formal)
        client_summary.pop("raw_sha256")
        results[str(split)] = {
            "run_id": accepted["run_id"],
            "accepted_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "provider": mapped,
            "formal_metrics": metrics,
            "independent_output_tps": audited_formal["output_tokens_per_s"],
            "client_windows": client_summary,
            "phases": [{k: v for k, v in phase.items() if k != "timestamps_s"} for phase in audited],
        }
    requested = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
    left, right = (results[split]["formal_metrics"] for split in ("22", "5"))
    return {"scope": "One sequential same-host model pair. Cold 32K/C16, with 16 warm-up and 32 scored requests per arm.",
            "arms": results, "change_percent": {metric: 100 * (right[metric] / left[metric] - 1)
                                                for metric in requested}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("reference_tools", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.reference_tools), indent=2))
