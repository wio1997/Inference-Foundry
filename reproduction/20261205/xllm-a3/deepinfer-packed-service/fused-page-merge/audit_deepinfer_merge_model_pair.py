"""Audit the packed DeepInfer comparison without depending on warmup timing."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess
import sys


HEAD_TILE_SHA = "85afbb00bd6459ae4b37a6661d4608ab1ad0832e99c40364a14a7df4ff0aa7c2"
BASELINE_SHA = "d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51"
PREFILL_REL = "deepinfer/ascend_910c/ops/attention_prefill_packed.py"
LAYOUT_FIELDS = ("engine", "deepinfer_revision", "image_id", "client_image_id", "host_id",
                 "model_index_sha256", "server_request_timeout_seconds")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture_candidate(run):
    cid = (run / "container.id").read_text().strip()
    info, = json.loads(subprocess.check_output(["docker", "inspect", cid], timeout=15))
    assert info["State"]["Running"]
    assert info["Config"]["Labels"]["task18.run"] == f"task18-deepinfer285-{run.suffix[1:]}"
    env = dict(item.split("=", 1) for item in info["Config"]["Env"] if "=" in item)
    checked = ("DEEPINFER_TASK18_PACKED_PREFILL", "DEEPINFER_TASK18_PACKED_PREFILL_AUDIT",
               "DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE", "DEEPINFER_USE_NEXTN_DECODE")
    assert [env.get(name) for name in checked] == ["1", "0", "1", "4"]
    mount, = (item for item in info["Mounts"] if item["Destination"] == "/deepinfer-source")
    assert not mount["RW"]
    source_digest = digest(Path(mount["Source"]) / PREFILL_REL)
    assert source_digest == HEAD_TILE_SHA
    return {"image": info["Image"], "source_sha256": source_digest, "readonly_source": True,
            "container_id_sha256": digest(run / "container.id"), "flags": {key: env[key] for key in checked}}


def audit(run, tools, expected_source, length=32768):
    sys.path.insert(0, str(tools))
    from analyze_stream_timeline import load_times
    from export_sglang_receipt import inspect_phase

    evidence = run / "aisbench"
    scope = json.loads((evidence / "measurement_scope.json").read_bytes())
    pairs = [row.split() for row in (run / "packed-overlay.sha256").read_text().splitlines()]
    assert [sha for sha, path in pairs if path == "attention_prefill_packed.py"] == [expected_source]
    result = {"measurement_scope": {name: scope[name] for name in LAYOUT_FIELDS},
              "prefill_source_sha256": expected_source, "phases": {}}
    ownership = [json.loads(line) for line in (evidence / "ownership.jsonl").read_bytes().splitlines()]
    for phase in ("warmup", "formal"):
        path = evidence / f"{phase}_{length}_validated.json"
        proof = json.loads(path.read_bytes())
        assert proof["steady_activity_passed"] and not proof["changed_compile_artifacts"]
        req = proof["request"]
        assert req["exact_actual_inputs_match_shared_dataset"]
        assert (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"]) == (
            length, 16 if phase == "warmup" else 32, 1024, 16)
        timeline = inspect_phase(
            evidence, dict(req, SQLite_timestamp_contract=proof["timing"],
                           steady_activity={"observed_activity": False}), load_times,
        )
        prefix = f"{phase}_{length}_"
        sizes = Counter(row["phase"] for row in ownership if row["phase"].startswith(prefix))
        assert sizes[f"{prefix}during"] > 0
        assert all(row["task_pids"] == 16 and row["foreign_processes"] == 0 for row in ownership
                   if row["phase"].startswith(prefix))
        audited = {
            "client": timeline, "validated_sha256": digest(path), "phase_ownership_samples": dict(sizes),
        }
        if phase == "formal":
            stats = proof["aisbench"]
            assert isclose(timeline["output_tokens_per_s"], stats["aggregate_output_tokens_per_s"], abs_tol=.001)
            audited["latency_ms"] = {
                k: stats[k] for k in ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
            }
        result["phases"][phase] = audited
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    capture = sub.add_parser("capture-head-tiles")
    capture.add_argument("run", type=Path)
    receipt = sub.add_parser("audit")
    receipt.add_argument("run", type=Path)
    receipt.add_argument("reference_tools", type=Path)
    sources = receipt.add_mutually_exclusive_group()
    sources.add_argument("--head-tiles", action="store_true")
    sources.add_argument("--expected-source-sha256")
    receipt.add_argument("--input-tokens", type=int, default=32768)
    args = cli.parse_args()
    if args.operation == "capture-head-tiles":
        payload = capture_candidate(args.run)
    else:
        source = HEAD_TILE_SHA if args.head_tiles else args.expected_source_sha256 or BASELINE_SHA
        payload = audit(args.run, args.reference_tools, source, args.input_tokens)
    print(json.dumps(payload, indent=2))
