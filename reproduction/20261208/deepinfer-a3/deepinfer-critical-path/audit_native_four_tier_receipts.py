"""Recompute native-framework scored phases from raw SQLite and quality receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


PROFILES = (32768, 65536, 131072, 262144)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_native_phase(root, raw, profile, phase, engine, inspect_phase, load_times):
    saved = read(raw)
    request = saved["request"]
    count = 16 if phase == "warmup" else 32
    expected = (profile, phase, count, 1024, 16)
    observed = tuple(request[key] for key in ("input_tokens", "phase", "successful", "output_tokens", "max_concurrency"))
    if observed != expected:
        raise ValueError(f"Request contract changed for {profile} {phase}: {observed}")
    if not saved["steady_activity_passed"] or saved["compile_markers"] or saved["changed_compile_artifacts"]:
        raise ValueError(f"The retained {profile} {phase} window had compiler activity")
    if engine == "xllm" and not saved["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]:
        raise ValueError(f"xLLM cold-prefix counters failed for {profile} {phase}")
    normalized = {**request, "steady_activity": {"observed_activity": False},
                  "SQLite_timestamp_contract": saved["timing"]}
    result = inspect_phase(root, normalized, load_times)
    result["accepted_request_receipt_sha256"] = digest(raw)
    if phase == "formal":
        metrics = saved["aisbench"]
        if not math.isclose(metrics["aggregate_output_tokens_per_s"], result["output_tokens_per_s"], abs_tol=.001):
            raise ValueError(f"The reported aggregate differs from the SQLite rate for {profile}")
        result["latency_ms"] = {k: metrics[k] for k in ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")}
    return result


def quality(path, profile):
    receipt = read(path)
    cases, controls = receipt["cases"], receipt["short_controls"]
    if (receipt["input_tokens"], len(cases), len(controls)) != (profile, 16, 2):
        raise ValueError(f"Incorrect quality cases for {profile}")
    if not all(row["exact_rendered_answer"] for row in cases + controls):
        raise ValueError(f"A fixed answer failed for {profile}")
    return {"input_tokens": profile, "fixed_answer_exact": 16, "short_positive_controls_exact": 2,
            "receipt_sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--engine", choices=("deepinfer", "xllm"), required=True)
    parser.add_argument("--receipt-tools", type=Path, required=True)
    parser.add_argument("--reference-tools", type=Path, required=True)
    parser.add_argument("--profiles", choices=PROFILES, type=int, nargs="+", default=PROFILES)
    args = parser.parse_args()
    sys.path[:0] = [str(args.receipt_tools.resolve(strict=True)), str(args.reference_tools.resolve(strict=True))]
    from analyze_stream_timeline import load_times
    from export_sglang_receipt import inspect_phase

    run = args.run.resolve(strict=True)
    root = run / "aisbench"
    scope = read(root / "measurement_scope.json")
    if scope["engine"] != args.engine:
        parser.error("The selected run is from a different engine")
    phases = [inspect_native_phase(root, root / f"{phase}_{profile}_validated.json", profile, phase, args.engine,
                                   inspect_phase, load_times)
              for profile in args.profiles for phase in ("warmup", "formal")]
    answers = [quality(run / f"fixed-answer-{profile}.json", profile) for profile in args.profiles]
    print(json.dumps({"engine": args.engine, "phases": phases, "fixed_answer_quality": answers,
                      "measurement_scope_sha256": digest(root / "measurement_scope.json")}, indent=2))


if __name__ == "__main__":
    main()
