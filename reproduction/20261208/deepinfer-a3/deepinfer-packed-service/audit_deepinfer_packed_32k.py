"""Capture the running packed candidate and cross-check its completed cold 32K score."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def capture(run, output):
    cid = (run / "container.id").read_text().strip()
    inspected, = json.loads(subprocess.check_output(["docker", "inspect", cid], timeout=15))
    assert inspected["State"]["Running"]
    expected = f"task18-deepinfer285-{run.suffix[1:]}"
    assert inspected["Config"]["Labels"]["task18.run"] == expected
    env = dict(item.split("=", 1) for item in inspected["Config"]["Env"] if "=" in item)
    assert env["DEEPINFER_TASK18_PACKED_PREFILL"] == "1"
    assert env["DEEPINFER_TASK18_PACKED_PREFILL_AUDIT"] == "0"
    mount, = (row for row in inspected["Mounts"] if row["Destination"] == "/deepinfer-source")
    assert not mount["RW"]
    source = Path(mount["Source"])
    files = (
        "deepinfer/ascend_910c/ops/attention_prefill_packed.py",
        "deepinfer/model_executor/layers/attention_backend.py",
        "deepinfer/hugging_face/weights.py",
    )
    mounted = {name: checksum(source / name) for name in files}
    assert mounted[files[0]] == "d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51"
    assert mounted[files[2]] == "13e7db49edc14a74f2fe9d7fe048ff0296ec7e86f2502c8b8a498570260400ed"
    record = {
        "container_id_sha256": checksum(run / "container.id"),
        "image_id": inspected["Image"],
        "scope_sha256": checksum(run / "aisbench/measurement_scope.json"),
        "mount_readonly": True,
        "mounted_sources": mounted,
        "packed_prefill": 1,
        "packed_audit": 0,
        "gpu_memory_utilization": env["TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION"],
    }
    output.write_text(json.dumps(record, indent=2) + "\n")


def audit(run, control, identity, tools):
    sys.path.insert(0, str(tools))
    from analyze_stream_timeline import load_times
    from export_sglang_receipt import inspect_phase

    root = run / "aisbench"
    root_ref = control / "aisbench"
    scope = read(root / "measurement_scope.json")
    reference_scope = read(root_ref / "measurement_scope.json")
    runtime = read(identity)
    assert checksum(root / "measurement_scope.json") == runtime["scope_sha256"]
    assert checksum(run / "container.id") == runtime["container_id_sha256"]
    assert runtime["image_id"] == scope["image_id"]
    same = ("engine", "deepinfer_revision", "image_id", "client_image_id", "host_id", "model_index_sha256")
    assert all(scope[name] == reference_scope[name] for name in same)

    def result(where):
        path = where / "formal_32768_validated.json"
        record = read(path)
        assert record["steady_activity_passed"]
        planned = dict(record["request"], SQLite_timestamp_contract=record["timing"],
                       steady_activity={"observed_activity": False})
        timeline = inspect_phase(where, planned, load_times)
        stats = record["aisbench"]
        assert isclose(timeline["output_tokens_per_s"], stats["aggregate_output_tokens_per_s"], abs_tol=0.001)
        seq_ttft_ms = [1000 * (row["first_token"] - row["start"]) for row in timeline["timestamps_s"]]
        assert isclose(sum(seq_ttft_ms) / len(seq_ttft_ms), stats["ttft_mean_ms"], abs_tol=1.0)
        metrics = {k: stats[k] for k in ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")}
        return {"metrics": metrics, "client": timeline, "validated_sha256": checksum(path)}

    rows = [json.loads(s) for s in (root / "ownership.jsonl").read_text().splitlines() if s.strip()]
    ownership = Counter((r["phase"], r["task_pids"], r["foreign_processes"]) for r in rows
                        if r["phase"].startswith("formal_32768_"))
    assert ownership and all(task == 16 and foreign == 0 for _, task, foreign in ownership)
    assert ("formal_32768_during", 16, 0) in ownership
    qualified, best_control = result(root), result(root_ref)
    return {
        "packed": qualified,
        "head32_control": best_control,
        "same_measurement_fields": list(same),
        "server_timeouts_seconds": [scope["server_request_timeout_seconds"], reference_scope["server_request_timeout_seconds"]],
        "ownership_samples": [{"phase": p, "task_pids": n, "foreign_processes": f, "count": k}
                              for (p, n, f), k in sorted(ownership.items())],
        "runtime": runtime,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("capture")
    live.add_argument("run", type=Path)
    live.add_argument("output", type=Path)
    replay = modes.add_parser("audit")
    for name in ("run", "control", "identity", "tools"):
        replay.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.run, args.output)
    else:
        print(json.dumps(audit(args.run, args.control, args.identity, args.tools), indent=2))
