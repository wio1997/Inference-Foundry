"""Record each remaining DeepInfer tier without promoting compile-affected phases."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from math import isclose
import json
import sys
import time

from audit_deepinfer_packed_32k import capture, checksum, read


def formal_result(raw, length, identity):
    from analyze_stream_timeline import load_times
    from export_sglang_receipt import inspect_phase

    path = raw / f"formal_{length}_validated.json"
    report = read(path)
    scope = read(raw / "measurement_scope.json")
    assert identity["scope_sha256"] == checksum(raw / "measurement_scope.json")
    assert identity["container_id_sha256"] == checksum(raw.parent / "container.id")
    assert identity["image_id"] == scope["image_id"]
    request = report["request"]
    assert (request["input_tokens"], request["output_tokens"], request["successful"], request["max_concurrency"]) == (
        length, 1024, 32, 16,
    )
    assert request["phase"] == "formal" and request["exact_actual_inputs_match_shared_dataset"]
    sample_phases = Counter()
    for line in (raw / "ownership.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["phase"].startswith(f"formal_{length}_"):
            assert row["task_pids"] == 16 and row["foreign_processes"] == 0
            sample_phases[row["phase"]] += 1
    assert sample_phases[f"formal_{length}_during"] > 0
    metrics = report["aisbench"]
    result = {
        "input_tokens": length,
        "validated_sha256": checksum(path),
        "frozen_inputs_exact": True,
        "responses": 32,
        "output_tokens_per_response": 1024,
        "concurrency": 16,
        "steady_activity_passed": report["steady_activity_passed"],
        "compile_file_changes": len(report["changed_compile_artifacts"]),
        "ownership_samples": dict(sample_phases),
        "metrics": {k: metrics[k] for k in (
            "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms",
            "aggregate_output_tokens_per_s", "duration_s",
        )},
    }
    if result["steady_activity_passed"]:
        phase = dict(request, SQLite_timestamp_contract=report["timing"], steady_activity={"observed_activity": False})
        audited = inspect_phase(raw, phase, load_times)
        assert isclose(audited["output_tokens_per_s"], metrics["aggregate_output_tokens_per_s"], abs_tol=0.001)
        result["independent_sqlite_tps"] = audited["output_tokens_per_s"]
        result["sqlite_source_sha256"] = audited["source_sha256"]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "group", "stage", "reference_tools"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_tools))
    identity = args.stage / "runtime-identity.json"
    capture(args.run, identity)
    deadline = time.monotonic() + 12000
    for length in (65536, 131072, 262144):
        path = args.run / f"aisbench/formal_{length}_validated.json"
        while True:
            try:
                read(path)
                break
            except (FileNotFoundError, json.JSONDecodeError):
                if time.monotonic() >= deadline or (args.group / "remaining.exit").is_file():
                    raise SystemExit(f"Formal {length} receipt unavailable")
                time.sleep(25)
        receipt = formal_result(args.run / "aisbench", length, read(identity))
        target = args.stage / f"formal-{length}.json"
        pending = target.with_suffix(".json.next")
        pending.write_text(json.dumps(receipt, indent=2) + "\n")
        pending.replace(target)
