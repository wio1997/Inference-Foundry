"""Audit formal windows and compute the 910C single-framework target by input size."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


PROFILES = (32768, 65536, 131072, 262144)
DRAFT_COMPARATORS = ("vllm", "deepinfer", "xllm")
STANDALONE = ("stock_sglang", *DRAFT_COMPARATORS)
LATENCIES = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read_profiles(sources, engine):
    measurements = {}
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
    return measurements, provenance


def summarize(inputs):
    records, sources = {}, {}
    for role, paths in inputs.items():
        engine = "sglang" if role.endswith("sglang") else role
        records[role], sources[role] = read_profiles(paths, engine)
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
        })
    return {"scope": "Measured source receipts from one 910C host. Host association must be verified by the caller.",
            "concurrency": 16, "output_tokens": 1024, "provenance": sources, "profiles": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for role in (*STANDALONE, "fused_sglang"):
        parser.add_argument("--" + role.replace("_", "-"), type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(vars(args)), indent=2))
