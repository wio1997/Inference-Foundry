"""Determine which SGLang QLI costs the proposed virtual-page replay can address."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def summary(model, device, micro):
    baseline, baseline_sha = read(model)
    trace, trace_sha = read(device)
    probe, probe_sha = read(micro)
    observed, = (row for row in baseline["profiles"] if row["input_tokens"] == 262144)
    first_union = trace["first_window_reference"]["matched_device_union_ms"]
    late = trace["last_window_verified_intervals"]
    qli, = (row for row in late["top_activity_unions"] if row["activity"] == "VllmAscendQuantLightningIndexerV2")
    micro_case, = (row for row in probe["cases"] if row["rows"] == 2048 and row["end"] == 262144)
    if not micro_case["native_chronological_finalizer_exact"]:
        raise ValueError("The native chronological finalizer must match")
    if trace["matched_workload"]["input_tokens"] != 262144:
        raise ValueError("Expected the verified 256K model profiling windows")
    micro_per_call = micro_case["virtual_score_ms"] + micro_case["triton_restore_ms"]
    prep = micro_case["prepare_ms"]
    stock = micro_case["stock_ms"]
    scenarios = []
    for calls in (1, 2, 4, 8):
        new = calls * micro_per_call + prep
        old = calls * stock
        scenarios.append({"calls_reusing_one_preparation": calls, "stock_micro_ms": old, "virtual_micro_ms": new,
                          "micro_time_saved_percent": 100 * (old - new) / old})
    batch_tokens = 32 * 1024
    current = observed["candidate_tps"]
    floor = observed["fusion_tps_requirement_lower_bound"]
    return {
        "scope": "Budget from separate scoped sources: accepted SGLang 256K client wall, an isolated late device profiling window, and a synthetic 2048-row QLI microbenchmark. The reuse scenarios are conditional microbenchmark arithmetic, not projected model throughput.",
        "input_tokens": 262144,
        "source_sha256": {"client_budget": baseline_sha, "device_prefill_pair": trace_sha, "virtual_qli_probe": probe_sha},
        "client_budget": {"engram_only_tps": current, "provisional_target_tps": floor,
                          "seconds_to_remove_from_formal_wall": batch_tokens / current - batch_tokens / floor,
                          "formal_wall_reduction_percent_needed": 100 * (1 - current / floor)},
        "device_scope": {"first_chunk_union_ms": first_union, "last_chunk_union_ms": late["matched_device_union_ms"],
                         "last_chunk_qli_union_ms": qli["union_ms"], "last_chunk_qli_calls": qli["count"],
                         "max_device_union_percent_covered_by_all_qli": 100 * qli["union_ms"] / late["matched_device_union_ms"],
                         "scope": "Activity coverage only. Removing QLI could save less due to overlap and dependencies."},
        "synthetic_micro_scope": {"prepared_once_ms": prep, "stock_per_call_ms": stock,
                                  "virtual_score_and_restore_per_call_ms": micro_per_call,
                                  "reuse_count_scenarios": scenarios},
        "model_probe": "Rearm the previously resource-timed-out service differential. Match chronological indices at the real late C1 chunk and count how often the same prepared page table is reused within one forward. The verification-enabled run is not a performance score.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("client_budget", "device_prefill_pair", "virtual_qli_probe"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.client_budget, args.device_prefill_pair, args.virtual_qli_probe), indent=2))
