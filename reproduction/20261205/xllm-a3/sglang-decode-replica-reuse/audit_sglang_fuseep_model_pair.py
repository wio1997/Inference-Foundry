"""Recompute the same-host SGLang two-provider comparison from accepted phases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from compare_cold_client_windows import summarize
from export_sglang_receipt import inspect_phase

PROFILES = (32768, 65536, 131072, 262144)
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")

def read(path):
    return json.loads(path.read_bytes())


def output_digests(root, phase):
    details = (root / phase["details"]).resolve(strict=True)
    if not details.is_relative_to(root):
        raise ValueError("Request details are outside the run")
    records = {}
    with details.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["data_id"]
            if key in records:
                raise ValueError("A formal input occurred twice")
            records[key] = (hashlib.sha256(row["input"].encode()).digest(),
                            hashlib.sha256(row["prediction"].encode()).digest())
    if len(records) != 32:
        raise ValueError("Expected 32 retained outputs for the text comparison")
    return records


def audit(stage, reference_tools, profiles=PROFILES[:1], require_exit=True):
    sys.path.insert(0, str(reference_tools))
    from analyze_stream_timeline import load_times

    if require_exit and (stage / "pair.exit").read_text().strip() != "0":
        raise ValueError("The model comparison has not completed")
    launch = read(stage / "launch-preflight.json")
    if not launch["matched_launch_except_provider"]:
        raise ValueError("The provider is the intended execution difference")
    if len(set(profiles)) != len(profiles):
        raise ValueError("Each profile must be requested once")
    results, text = {}, {}
    expected = {(name, length) for name in ("warmup", "formal") for length in profiles}
    for split in (22, 5):
        part = stage / f"split-{split}"
        mapped = read(part / "provider-mapped.json")
        configured = launch["variants"][str(split)]
        if (mapped["mapped_processes"] != 16 or mapped["device_objects"] != configured["provider_device_objects"]
                or mapped["provider_sha256"] != configured["provider_library_sha256"]):
            raise ValueError(f"Provider identity is incomplete in split {split}")
        runtime = Path((part / "runtime.path").read_text().strip()).resolve(strict=True)
        receipt, = (runtime / "results/sglang").glob("*/accepted_phases.json")
        accepted = read(receipt)
        checks = [phase for phase in accepted["phase_checks"] if phase["input_tokens"] in profiles]
        if (accepted["engine"] != "sglang" or len(checks) != len(expected)
                or {(phase["phase"], phase["input_tokens"]) for phase in checks} != expected):
            raise ValueError(f"Expected phase receipts are incomplete in split {split}")
        records = {}
        for length in profiles:
            metric, = (row for row in accepted["formal_metrics"] if row["input_tokens"] == length)
            pair = [phase for phase in checks if phase["input_tokens"] == length]
            formal, = (phase for phase in pair if phase["phase"] == "formal")
            audited = [inspect_phase(receipt.parent, phase, load_times) for phase in pair]
            raw, = (phase for phase in audited if phase["phase"] == "formal")
            if not math.isclose(raw["output_tokens_per_s"], metric["aggregate_output_tokens_per_s"], abs_tol=0.001):
                raise ValueError(f"Formal output TPS and published aggregate differ in split {split}, {length}")
            client = summarize(raw)
            del client["raw_sha256"]
            records[str(length)] = {
                "formal_metrics": metric, "independent_output_tps": raw["output_tokens_per_s"],
                "client_windows": client,
                "phases": [{k: v for k, v in phase.items() if k != "timestamps_s"} for phase in audited],
            }
            text[split, length] = output_digests(receipt.parent, formal)
        results[str(split)] = {
            "run_id": accepted["run_id"],
            "accepted_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "provider": mapped,
            "profiles": records,
        }
    changes = {}
    for length in profiles:
        left, right = (results[split]["profiles"][str(length)]["formal_metrics"] for split in ("22", "5"))
        left_outputs, right_outputs = (text[split, length] for split in (22, 5))
        if left_outputs.keys() != right_outputs.keys() or any(left_outputs[key][0] != right_outputs[key][0]
                                                              for key in left_outputs):
            raise ValueError(f"Formal inputs do not match across the two arms at {length}")
        changes[str(length)] = {
            "change_percent": {metric: 100 * (right[metric] / left[metric] - 1) for metric in METRICS},
            "identical_streamed_text": sum(left_outputs[key][1] == right_outputs[key][1] for key in left_outputs),
            "compared_streamed_texts": len(left_outputs),
        }
    summary = {"scope": "One sequential cold C16 pair per profile, 16 warm-up and 32 formal requests per arm. "
               "Streamed text equality is checked per frozen input and does not measure model accuracy.",
               "arms": results, "comparison": changes}
    if tuple(profiles) == (32768,):
        summary["change_percent"] = changes["32768"]["change_percent"]
        for arm in results.values():
            arm.update(arm["profiles"]["32768"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("reference_tools", type=Path)
    parser.add_argument("--profiles", type=int, nargs="+", choices=PROFILES, default=PROFILES[:1])
    parser.add_argument("--completed-phases-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.reference_tools, args.profiles, not args.completed_phases_only), indent=2))
