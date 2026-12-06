#!/usr/bin/env python3
"""Join the accepted TASK-18 C16 results without mixing engine revisions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from export_sglang_receipt import PROFILES


BASELINES = ("sglang", "vllm", "xllm", "deepinfer")
CURRENT_XLLM = "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"
DEEPINFER_PR285 = "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"
CLIENT = "sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76"
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read(path):
    return json.loads(path.read_bytes())


def formal_metric(metrics, length):
    if (metrics.get("input_tokens"), metrics.get("requests"), metrics.get("successful_requests"),
            metrics.get("output_tokens"), metrics.get("configured_concurrency")) != (length, 32, 32, 1024, 16):
        raise ValueError("The formal workload is outside the 32-request C16/1024 contract")
    if metrics.get("status") != "validated_actual_AISBench_requests_and_aggregates":
        raise ValueError("AISBench aggregates have not been validated")
    result = {name: float(metrics[name]) for name in METRICS}
    duration = float(metrics["duration_s"])
    if not all(math.isfinite(value) and value > 0 for value in [duration, *result.values()]):
        raise ValueError("The reported duration or performance metric is invalid")
    if not math.isclose(32768 / duration, result["aggregate_output_tokens_per_s"], rel_tol=1e-6, abs_tol=.001):
        raise ValueError("Output TPS does not match the completed requests and duration")
    return result


def indexed(items, fields):
    out = {}
    for item in items:
        key = tuple(item[field] for field in fields)
        if key in out:
            raise ValueError(f"Multiple results for one phase or profile: {key}")
        out[key] = item
    return out


def read_audited(path, engine):
    receipt = read(path)
    if receipt.get("engine") != engine:
        raise ValueError(f"This input requires an audited {engine} receipt")
    phases = indexed(receipt["phases"], ("input_tokens", "phase"))
    metrics = indexed(receipt["formal_metrics"], ("input_tokens",))
    rows, missing = {}, {}
    for length in PROFILES:
        try:
            for phase, count in (("warmup", 16), ("formal", 32)):
                row = phases[length, phase]
                if (row["valid_requests"], row["peak_client_concurrency"], row["output_tokens_per_request"]) != (count, 16, 1024):
                    raise ValueError(f"Invalid {phase} scope")
                if row["steady_activity"]["observed_activity"]:
                    raise ValueError(f"Compilation observed in {phase}")
            rows[length] = formal_metric(metrics[length,], length)
            if not math.isclose(rows[length]["aggregate_output_tokens_per_s"],
                                phases[length, "formal"]["output_tokens_per_s"], abs_tol=.001):
                del rows[length]
                raise ValueError("The audited client timing and AISBench output TPS differ")
        except (KeyError, ValueError) as error:
            missing[length] = str(error)
    return rows, missing, {"run_id": receipt["run_id"], "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_sglang(path):
    return read_audited(path, "sglang")


def read_vllm(audit_path):
    audit = read(audit_path)
    if (audit["engine"], audit["formal_tiers_verified"], audit["warmup_tiers_verified"],
            audit["request_clocks_verified"]) != ("vllm", 4, 4, 192):
        raise ValueError("The vLLM reference must contain the audited four-tier replay")
    rows, sources = {}, {}
    for name in audit["published_tier_receipts"]:
        path = (audit_path.parent / name).resolve(strict=True)
        if path.parent != audit_path.parent.resolve():
            raise ValueError("A vLLM tier receipt must stay beside its audit")
        reference = read(path)
        if (reference["run_id"], reference["image_id"], reference["model"]) != (
                audit["run_id"], audit["original_image_id"], "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"):
            raise ValueError("The vLLM tier does not match the audited run, image and model")
        tier, _, source = read_audited(path, "vllm")
        length, = tier
        if length in rows:
            raise ValueError("Multiple audited vLLM receipts for one tier")
        rows[length] = tier[length]
        sources[str(length)] = source["receipt_sha256"]
    if set(rows) != set(PROFILES):
        raise ValueError("The vLLM reference is missing a frozen input length")
    return rows, {}, {
        "run_id": audit["run_id"],
        "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "tier_receipts_sha256": sources,
    }


def native_phase(path, phase, length, count, engine):
    row = read(path)
    request = row["request"]
    timing = row["timing"]
    if (request["phase"], request["input_tokens"], request["successful"], request["output_tokens"],
            request["max_concurrency"]) != (phase, length, count, 1024, 16):
        raise ValueError(f"Invalid {phase} workload")
    if not (request["exact_actual_inputs_match_shared_dataset"] and timing["SQLite_contained_by_CLI_wall"]
            and row["steady_activity_passed"]):
        raise ValueError(f"Unverified {phase} inputs, timing, or steady execution")
    if engine == "xllm" and not row["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]:
        raise ValueError(f"Unverified {phase} cold-prefix admissions")
    return row


def read_native(path, engine):
    scope_path = path / "measurement_scope.json"
    if not scope_path.is_file():
        return {}, {length: "Missing measured runtime scope" for length in PROFILES}, {}
    scope = read(scope_path)
    common = (scope.get("engine") == engine and scope.get("client_image_id") == CLIENT
              and scope.get("host_id") and scope.get("model_index_sha256"))
    if engine == "xllm":
        pinned = scope.get("image_id") == CURRENT_XLLM and scope.get("runtime_profile") == "current"
    else:
        pinned = scope.get("image_id") == DEEPINFER_PR285 and scope.get("deepinfer_revision") == "pr285"
    if not common or not pinned:
        return {}, {length: "Runtime scope differs from the current arm" for length in PROFILES}, {}
    rows, missing = {}, {}
    for length in PROFILES:
        try:
            native_phase(path / f"warmup_{length}_validated.json", "warmup", length, 16, engine)
            row = native_phase(path / f"formal_{length}_validated.json", "formal", length, 32, engine)
            values = formal_metric(row["aisbench"], length)
            if not math.isclose(values["aggregate_output_tokens_per_s"], row["request"]["output_tokens_per_s"], abs_tol=.001):
                raise ValueError("The validated phase and AISBench output TPS differ")
            rows[length] = values
        except FileNotFoundError:
            missing[length] = "Missing terminal phase validation"
        except (KeyError, ValueError) as error:
            missing[length] = str(error)
    return rows, missing, scope


def make_comparison(data, same_host_reviewed):
    scopes = {engine: entry[2] for engine, entry in data.items() if entry and entry[2]}
    native_match = all(engine in scopes for engine in ("xllm", "deepinfer")) and (
        scopes["xllm"]["host_id"], scopes["xllm"]["model_index_sha256"]
    ) == (scopes["deepinfer"]["host_id"], scopes["deepinfer"]["model_index_sha256"])
    shared_scope_verified = bool(same_host_reviewed and native_match and
                                 all(engine in scopes for engine in BASELINES))
    profiles = []
    for length in PROFILES:
        scores = {engine: entry[0][length] for engine, entry in data.items() if entry and length in entry[0]}
        missing = [engine for engine in BASELINES if engine not in scores]
        result = {"input_tokens": length, "baseline_metrics": {
            engine: scores[engine] for engine in BASELINES if engine in scores
        }, "missing_baselines": missing}
        if result["baseline_metrics"]:
            result["minimum_fusion_tps_from_available_baselines"] = 1.5 * max(
                metric["aggregate_output_tokens_per_s"] for metric in result["baseline_metrics"].values()
            )
        if "vllm" in scores:
            vllm_tps = scores["vllm"]["aggregate_output_tokens_per_s"]
            result["standalone_to_vllm_throughput_ratio"] = {
                name: scores[name]["aggregate_output_tokens_per_s"] / vllm_tps
                for name in ("xllm", "deepinfer") if name in scores
            }
        if not missing and shared_scope_verified:
            best = max(scores[engine]["aggregate_output_tokens_per_s"] for engine in BASELINES)
            result["best_baseline_tps"] = best
            result["best_baselines"] = [engine for engine in BASELINES if scores[engine]["aggregate_output_tokens_per_s"] == best]
            result["required_fusion_tps"] = best * 1.5
            result["standalone_throughput_targets_met"] = all(
                result["standalone_to_vllm_throughput_ratio"][name] > 1.0
                for name in ("xllm", "deepinfer")
            )
            if "fusion" in scores:
                ratio = scores["fusion"]["aggregate_output_tokens_per_s"] / best
                result["fusion_to_best_ratio"] = ratio
                result["throughput_target_met"] = ratio >= 1.5
        if "fusion" in scores:
            result["fusion_metrics"] = scores["fusion"]
        profiles.append(result)
    return {
        "scope": "One formal single-node C16 campaign per included arm; TTFT and TPOT include mean and P99.",
        "cross_engine_scope_verified": shared_scope_verified,
        "baseline_full4_verified": shared_scope_verified and all(not row["missing_baselines"] for row in profiles),
        "standalone_throughput_targets_met_all4": all(
            row.get("standalone_throughput_targets_met") is True for row in profiles
        ),
        "fusion_throughput_target_met_all4": all(row.get("throughput_target_met") is True for row in profiles),
        "source_scopes": scopes,
        "excluded_phases": {engine: entry[1] for engine, entry in data.items() if entry and entry[1]},
        "profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang", type=Path, required=True, help="Audited standalone SGLang receipt")
    parser.add_argument("--vllm-audit", type=Path, help="Audit of the current four-tier vLLM 0.32.0rc1 replay")
    parser.add_argument("--xllm", type=Path, help="Current xLLM run's aisbench directory")
    parser.add_argument("--deepinfer", type=Path, help="PR #285 DeepInfer run's aisbench directory")
    parser.add_argument("--fusion", type=Path, help="Audited fused SGLang receipt")
    parser.add_argument("--same-host-reviewed", action="store_true",
                        help="All included arms have been checked for matched node, model, frozen inputs and launch semantics")
    args = parser.parse_args()
    data = {"sglang": read_sglang(args.sglang), "vllm": None, "xllm": None, "deepinfer": None, "fusion": None}
    if args.vllm_audit is not None:
        data["vllm"] = read_vllm(args.vllm_audit)
    for engine in ("xllm", "deepinfer"):
        path = getattr(args, engine)
        if path is not None:
            data[engine] = read_native(path, engine)
    if args.fusion is not None:
        data["fusion"] = read_sglang(args.fusion)
    print(json.dumps(make_comparison(data, args.same_host_reviewed), indent=2))


if __name__ == "__main__":
    main()
