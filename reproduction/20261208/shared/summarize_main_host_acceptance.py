"""Audit formal windows and compute the 910C single-framework target by input size."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path


PROFILES = (32768, 65536, 131072, 262144)
DRAFT_COMPARATORS = ("vllm", "deepinfer", "xllm")
STANDALONE = ("stock_sglang", *DRAFT_COMPARATORS)
REPLACEMENT_ROLES = ("xllm", "deepinfer", "fused_sglang")
LATENCIES = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read_profiles(sources, engine):
    measurements = {}
    post_first_spans = {}
    provenance = []
    for path in sources:
        raw = path.read_bytes()
        document = json.loads(raw)
        if document["engine"] != engine:
            raise ValueError(f"{path.name}: expected {engine}")
        provenance.append({"file": path.name, "sha256": sha256(raw).hexdigest()})
        latency_by_profile = {r["input_tokens"]: r for r in document.get("formal_metrics", [])}
        quality_by_profile = {r["input_tokens"]: r for r in document.get("fixed_answer_quality", [])}
        phases = {}
        for phase in document["phases"]:
            key = (phase["input_tokens"], phase["phase"])
            if key in phases or key[0] not in PROFILES or key[1] not in {"warmup", "formal"}:
                raise ValueError(f"{path.name}: unexpected or repeated phase {key}")
            phases[key] = phase
        for length, label in phases:
            if label != "formal":
                continue
            if length in measurements or (length, "warmup") not in phases:
                raise ValueError(f"{path.name}: missing warmup or repeated formal at {length}")
            formal = phases[(length, "formal")]
            for count, phase in ((16, phases[(length, "warmup")]), (32, formal)):
                if (phase["valid_requests"], phase["output_tokens_per_request"],
                        phase["peak_client_concurrency"]) != (count, 1024, 16):
                    raise ValueError(f"{path.name}: request contract differs at {length}")
                if phase["steady_activity"]["observed_activity"]:
                    raise ValueError(f"{path.name}: compiler activity at {length}")
                rows = phase["timestamps_s"]
                if len(rows) != count or any(not 0 <= row["start"] <= row["first_token"] <= row["end"] for row in rows):
                    raise ValueError(f"{path.name}: incomplete client timestamps at {length}")
                elapsed = max(row["end"] for row in rows) - min(row["start"] for row in rows)
                if (elapsed <= 0 or not math.isclose(elapsed, phase["client_duration_s"], abs_tol=0.001)
                        or not math.isclose(count * 1024 / elapsed, phase["output_tokens_per_s"], abs_tol=0.001)):
                    raise ValueError(f"{path.name}: duration or throughput mismatch at {length}")
            quality = quality_by_profile.get(length)
            if quality is not None and (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) != (16, 2):
                raise ValueError(f"{path.name}: fixed-answer quality failed at {length}")
            latency = formal.get("latency_ms") or latency_by_profile[length]
            measurements[length] = {
                "output_tps": formal["output_tokens_per_s"],
                "client_wall_s": formal["client_duration_s"],
                "latency_ms": {name: latency[name] for name in LATENCIES},
                "formal_receipt_file": path.name,
                "fixed_answer_quality": quality,
            }
            post_first_spans[length] = [row["end"] - row["first_token"] for row in formal["timestamps_s"]]
    return measurements, provenance, post_first_spans


class SearchBudgetExceeded(Exception):
    pass


def preserved_spans_can_fit(wall_s, spans_s, concurrency=16):
    """Test an optimistic makespan with all first tokens available immediately."""
    capacity = math.ceil(1000 * wall_s)
    spans = sorted((math.floor(1000 * span) for span in spans_s), reverse=True)
    if spans[0] > capacity or sum(spans) > concurrency * capacity:
        return False
    visited = 0

    @lru_cache(maxsize=None)
    def search(index, remaining):
        nonlocal visited
        if index == len(spans):
            return True
        visited += 1
        if visited > 100_000:
            raise SearchBudgetExceeded
        duration = spans[index]
        previous = -1
        for slot, free in enumerate(remaining):
            if free < duration:
                break
            if free == previous:
                continue
            previous = free
            after = list(remaining)
            after[slot] -= duration
            if search(index + 1, tuple(sorted(after, reverse=True))):
                return True
        return False

    try:
        return search(0, (capacity,) * concurrency)
    except SearchBudgetExceeded:
        return None


def summarize(inputs, replacements=None):
    records, sources, spans = {}, {}, {}
    for role, paths in inputs.items():
        engine = "sglang" if role.endswith("sglang") else role
        records[role], sources[role], spans[role] = read_profiles(paths, engine)
    selected = []
    for role, paths in (replacements or {}).items():
        if role not in REPLACEMENT_ROLES:
            raise ValueError(f"Unexpected replacement role: {role}")
        engine = "sglang" if role == "fused_sglang" else role
        for path in paths:
            candidates, candidate_sources, candidate_spans = read_profiles([path], engine)
            for length, measurement in candidates.items():
                previous = records[role][length]
                if measurement["fixed_answer_quality"] is None:
                    raise ValueError(f"{role} replacement at {length} lacks fixed-answer quality")
                if measurement["output_tps"] <= previous["output_tps"]:
                    raise ValueError(f"{role} replacement at {length} does not improve throughput")
                selected.append({
                    "engine": role,
                    "input_tokens": length,
                    "previous_receipt_file": previous["formal_receipt_file"],
                    "selected_receipt_file": measurement["formal_receipt_file"],
                    "previous_output_tps": previous["output_tps"],
                    "selected_output_tps": measurement["output_tps"],
                })
                records[role][length] = measurement
                spans[role][length] = candidate_spans[length]
            sources[role].extend(candidate_sources)
    rows = []
    for length in PROFILES:
        available = {role: data[length] for role, data in records.items() if length in data}
        missing = [role for role in STANDALONE if role not in available]
        best, best_row = max(
            ((role, row) for role, row in available.items() if role in STANDALONE),
            key=lambda pair: pair[1]["output_tps"],
        )
        target = 1.5 * best_row["output_tps"]
        wall_budget = 32 * 1024 / target
        fused = available.get("fused_sglang")
        vllm = available.get("vllm")
        comparisons = {
            role: None if vllm is None or role not in available
            else available[role]["output_tps"] > vllm["output_tps"]
            for role in ("xllm", "deepinfer")
        }
        span_fit = {}
        if fused is not None:
            span_fit["fused_at_measured_target"] = preserved_spans_can_fit(
                wall_budget, spans["fused_sglang"][length]
            )
        if vllm is not None:
            for role in ("xllm", "deepinfer"):
                if role in available:
                    span_fit[role + "_at_vllm_wall"] = preserved_spans_can_fit(
                        vllm["client_wall_s"], spans[role][length]
                    )
        rows.append({
            "input_tokens": length,
            "measured": available,
            "missing_standalone": missing,
            "best_measured_standalone": best,
            "minimum_fusion_target_tps": target,
            "maximum_fusion_client_wall_s_at_target": wall_budget,
            "target_status": "complete_sources" if not missing else "partial_lower_bound",
            "fused_ratio_to_best_measured_standalone": fused["output_tps"] / best_row["output_tps"] if fused else None,
            "minimum_fusion_seconds_to_save": max(0.0, fused["client_wall_s"] - wall_budget) if fused else None,
            "fused_exceeds_target": None if missing or fused is None else fused["output_tps"] >= target,
            "standalones_exceed_vllm": comparisons,
            "optimistic_fit_with_observed_post_first_spans_unchanged": span_fit,
        })
    summary = {"scope": "Measured source receipts from one 910C host. Host association must be verified by the caller.",
               "span_fit_scope": "Assume every request is available immediately and keeps its measured time from first token to completion. Search an ideal packing into 16 concurrent slots, rounding durations down and budget up to milliseconds. False rules out meeting the budget by removing first-token waits alone under these assumptions. True does not establish a feasible serving schedule. Null means the finite CPU search did not decide.",
               "concurrency": 16, "output_tokens": 1024, "provenance": sources, "profiles": rows}
    if selected:
        summary["qualified_replacements"] = selected
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for role in (*STANDALONE, "fused_sglang"):
        parser.add_argument("--" + role.replace("_", "-"), type=Path, nargs="+", required=True)
    for role in REPLACEMENT_ROLES:
        parser.add_argument(f"--{role.replace('_', '-')}-replacement", type=Path, nargs="+", default=[])
    args = vars(parser.parse_args())
    replacements = {role: args.pop(role + "_replacement") for role in REPLACEMENT_ROLES}
    print(json.dumps(summarize(args, replacements), indent=2))
