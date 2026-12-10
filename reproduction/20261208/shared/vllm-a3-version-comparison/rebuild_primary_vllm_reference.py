"""Rebuild the accepted same-host matrix and replace its vLLM reference as a complete version."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILES = (32768, 65536, 131072, 262144)
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def sources(matrix, roots):
    by_name = {}
    for root in roots:
        for path in root.rglob("*.json"):
            by_name.setdefault(path.name, []).append(path)
    replacements = matrix.get("qualified_replacements", [])
    base, selected = {}, {}
    for role, receipts in matrix["provenance"].items():
        base[role], selected[role] = [], []
        later = {row["selected_receipt_file"] for row in replacements if row["engine"] == role}
        for receipt in receipts:
            path = next((p for p in by_name.get(receipt["file"], [])
                         if sha256(p.read_bytes()).hexdigest() == receipt["sha256"]), None)
            if path is None:
                raise ValueError(f"Missing frozen source {role}: {receipt['file']}")
            (selected if path.name in later else base)[role].append(path)
    return base, {role: paths for role, paths in selected.items() if paths}


def normalize(matrix):
    return {
        **matrix,
        "provenance": {role: [{k: v for k, v in row.items() if k != "source_ref"} for row in rows]
                       for role, rows in matrix["provenance"].items()},
        "qualified_replacements": sorted(matrix.get("qualified_replacements", []),
                                         key=lambda row: (row["engine"], row["input_tokens"], row["selected_receipt_file"])),
    }


def require_comparison(old, replacement, comparison):
    report = json.loads(comparison.read_bytes())
    receipt = json.loads(replacement.read_bytes())
    prior, = old["provenance"]["vllm"]
    if (not report["eight_raw_request_phases_verified"] or not receipt["full4_verified"]
            or report["vllm_032_receipt_sha256"] != prior["sha256"]
            or report["vllm_034_receipt_sha256"] != receipt["accepted_phases_sha256"]):
        raise ValueError("The replacement is not bound to the complete primary-host version audit")
    rows = report["profiles"]
    measured = receipt["formal_metrics"]
    if tuple(row["input_tokens"] for row in rows) != PROFILES or tuple(row["input_tokens"] for row in measured) != PROFILES:
        raise ValueError("The version comparison must contain all four input tiers")
    for prior_row, compared, candidate in zip(old["profiles"], rows, measured):
        baseline = prior_row["measured"]["vllm"]
        for name in METRICS:
            if compared["vllm_034"][name] != candidate[name]:
                raise ValueError(f"Candidate metric differs at {candidate['input_tokens']}: {name}")
            expected = baseline["output_tps"] if name == METRICS[0] else baseline["latency_ms"][name]
            tolerance = 0.001 if name == METRICS[0] else 0
            if abs(compared["vllm_032"][name] - expected) > tolerance:
                raise ValueError(f"Primary-host baseline contract differs at {candidate['input_tokens']}: {name}")
    return report


def rebuild(matrix, calculator, roots, replacement=None, comparison=None):
    previous = json.loads(matrix.read_bytes())
    base, qualified = sources(previous, roots)
    summarize = run_path(str(calculator))["summarize"]
    rebuilt = summarize(base, qualified)
    if normalize(previous) != normalize(rebuilt):
        raise ValueError("Selected reference matrix does not reproduce from its pinned receipts")
    if replacement is None:
        return previous
    if comparison is None or "vllm" in qualified:
        raise ValueError("A complete same-host comparison and a single prior version are required")
    report = require_comparison(previous, replacement, comparison)
    base["vllm"] = [replacement]
    result = summarize(base, qualified)
    result["qualified_replacements"] = previous.get("qualified_replacements", [])
    for role, rows in previous["provenance"].items():
        if role != "vllm":
            result["provenance"][role] = rows
    for baseline, new in zip(previous["profiles"], result["profiles"]):
        if {k: v for k, v in baseline["measured"].items() if k != "vllm"} != {
            k: v for k, v in new["measured"].items() if k != "vllm"
        }:
            raise ValueError("A non-vLLM source changed during the switch")
    result["vllm_reference_version"] = {
        "image_tag": "v0.34.0rc1-a3",
        "compared_previous_receipt_sha256": report["vllm_032_receipt_sha256"],
        "new_accepted_phases_sha256": report["vllm_034_receipt_sha256"],
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("calculator", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--replacement", type=Path)
    parser.add_argument("--comparison", type=Path)
    print(json.dumps(rebuild(**vars(parser.parse_args())), indent=2))
