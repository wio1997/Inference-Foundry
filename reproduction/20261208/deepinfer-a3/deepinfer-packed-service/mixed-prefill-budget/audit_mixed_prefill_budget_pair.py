"""Verify the paired DeepInfer budget runs and summarize their measured timing."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from analyze_packed_timer_windows import analyze
from compare_cold_client_windows import summarize
from export_sglang_receipt import inspect_phase


LENGTH = 65536
CAPS = (0, 4096)
IDENTITY_KEYS = ("engine", "deepinfer_revision", "image_id", "client_image_id", "host_id", "model_index_sha256")
METRICS = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read(path):
    return json.loads(path.read_bytes())


def read_output_ids(raw, phase):
    details = (raw / phase["details"]).resolve(strict=True)
    if not details.is_relative_to(raw):
        raise ValueError("Output details must stay in the measured run")
    with details.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    output = {row["data_id"]: (hashlib.sha256(row["input"].encode()).digest(),
                               hashlib.sha256(row["prediction"].encode()).digest()) for row in rows}
    if len(rows) != 32 or len(output) != 32:
        raise ValueError("Formal output comparison needs 32 distinct input IDs")
    return output


def inspect_run(run, load_times):
    raw = (run / "aisbench").resolve(strict=True)
    identity = read(raw / "measurement_scope.json")
    retained = {}
    formal_record = raw / f"formal_{LENGTH}_validated.json"
    phases = {}
    for name, count in (("warmup", 16), ("formal", 32)):
        path = raw / f"{name}_{LENGTH}_validated.json"
        receipt = read(path)
        request = receipt["request"]
        if (request["phase"], request["input_tokens"], request["successful"]) != (name, LENGTH, count):
            raise ValueError(f"Unexpected request receipt under {name}")
        if not receipt["steady_activity_passed"] or receipt["changed_compile_artifacts"] or receipt["compile_markers"]:
            raise ValueError(f"The {name} phase has compiler activity or did not qualify")
        phase = dict(request, SQLite_timestamp_contract=receipt["timing"], steady_activity={"observed_activity": False})
        phases[name] = phase
        checked = inspect_phase(raw, phase, load_times)
        metrics = {}
        if name == "formal":
            published = receipt["aisbench"]
            if not math.isclose(checked["output_tokens_per_s"], published["aggregate_output_tokens_per_s"], abs_tol=0.001):
                raise ValueError("Published TPS differs from independent formal SQLite TPS")
            metrics = {key: published[key] for key in METRICS}
        client = summarize(checked)
        retained[name] = {"outputs_per_s": checked["output_tokens_per_s"], "request_count": count,
                          "metrics": metrics, "client": client,
                          "validated_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    ownership = Counter()
    for row in (json.loads(line) for line in (raw / "ownership.jsonl").read_text().splitlines() if line):
        phase = row["phase"]
        if phase.startswith(f"formal_{LENGTH}_"):
            if row["task_pids"] != 16 or row["foreign_processes"] != 0:
                raise ValueError("The formal score has a foreign or missing device process")
            ownership[phase] += 1
    if not ownership[f"formal_{LENGTH}_during"]:
        raise ValueError("No device ownership sample was recorded during the formal run")
    return profile_identity(identity), {
        "measurements": retained,
        "ownership_samples": dict(ownership),
        "driver_timers": analyze(run / "engine.log", formal_record),
    }, read_output_ids(raw, phases["formal"])


def profile_identity(scope):
    return {key: scope[key] for key in IDENTITY_KEYS}


def compare(stage, tools, expected_extension):
    sys.path.insert(0, str(tools))
    from analyze_stream_timeline import load_times

    if (stage / "pair.exit").read_text().strip() != "0":
        raise ValueError("The two-arm controller has not finished successfully")
    arms, texts, identities = {}, {}, {}
    visited = set()
    for cap in CAPS:
        if (stage / f"arm-{cap}.exit").read_text().strip() != "0":
            raise ValueError(f"The {cap} arm failed")
        run = Path((stage / f"arm-{cap}.path").read_text().strip()).resolve(strict=True)
        if run in visited:
            raise ValueError("The two arms must be different actual runs")
        visited.add(run)
        witness = read(run / "mixed-budget-runtime.json")
        if witness != {"sha256": expected_extension, "mixed_prefill_max_tokens": cap, "prefill_any_attempt_interval": 1}:
            raise ValueError(f"The runtime scheduler witness mismatches arm {cap}")
        identities[cap], results, texts[cap] = inspect_run(run, load_times)
        arms[str(cap)] = {"runtime": witness, **results}

    if identities[0] != identities[4096]:
        raise ValueError("The arms used different host, model or image identities")
    before, after = (arms[str(cap)]["measurements"]["formal"] for cap in CAPS)
    left, right = (texts[cap] for cap in CAPS)
    if left.keys() != right.keys() or any(left[key][0] != right[key][0] for key in left):
        raise ValueError("Frozen input digests differ between the two arms")
    delta = {key: 100 * (after["metrics"][key] / before["metrics"][key] - 1) for key in METRICS}
    delta["outputs_per_s"] = 100 * (after["outputs_per_s"] / before["outputs_per_s"] - 1)
    return {"scope": "One sequential cold 64K C16 pair, same binary and benchmark config. "
                     "Runtime timers do not isolate device kernels and text equality is not an accuracy score.",
            "input_tokens": LENGTH, "arms": arms, "relative_change_percent": delta,
            "identical_streamed_text": sum(left[key][1] == right[key][1] for key in left),
            "paired_formal_inputs": len(left)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("reference_tools", type=Path)
    cli.add_argument("expected_extension")
    args = cli.parse_args()
    print(json.dumps(compare(args.stage, args.reference_tools, args.expected_extension), indent=2))
