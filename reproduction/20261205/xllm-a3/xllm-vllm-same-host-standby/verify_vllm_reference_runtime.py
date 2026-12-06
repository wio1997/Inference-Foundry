"""Verify archived single-node inputs and scoring commands before a run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


MANIFEST_SHA256 = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"
LENGTHS = (32768, 65536, 131072, 262144)
CLIENT = "sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def publish_manifest(destination, raw):
    if destination.is_file():
        assert destination.read_bytes() == raw
        return False
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        stream.write(raw)
        staged = Path(stream.name)
    try:
        os.link(staged, destination)
    finally:
        staged.unlink()
    return True


def verify(runtime, model, source, engine="vllm"):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256
    manifest = json.loads(raw)
    rows = manifest["profiles"]
    assert (manifest["concurrency"], manifest["output_tokens"], len(rows)) == (16, 1024, 8)
    assert {(row["input_tokens"], row["phase"]) for row in rows} == {
        (n, phase) for n in LENGTHS for phase in ("warmup", "formal")
    }
    config_plan = json.loads((runtime / "asset-plan.json").read_bytes())["files"]
    for row in rows:
        name = f'{row["phase"]}_input_{row["input_tokens"]}.jsonl'
        assert row["path"] == "/task/datasets/" + name
        assert row["requests"] == (16 if row["phase"] == "warmup" else 32)
        assert digest(runtime / "datasets" / name) == row["sha256"], name
        config = f'configs/aisbench_{engine}_{row["phase"]}_{row["input_tokens"]}.py'
        assert config in config_plan
    for rel, expected in config_plan.items():
        if rel.startswith("configs/"):
            assert digest(runtime / rel) == expected, rel

    state = json.loads((runtime / "assets-state.json").read_bytes())
    assert state["phase"] == "assets_prepared" and Path(state["model"]).resolve() == model
    controls = json.loads((runtime / "configs/weight_control_hashes.json").read_bytes())
    assert len(controls) == 6
    for rel, item in controls.items():
        assert digest(model / rel) == item["expected"], rel
    client = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", CLIENT],
                                     text=True, timeout=15).strip()
    assert client == f"{CLIENT} arm64"
    benchmark = runtime / "run_benchmark.py"
    plan_raw = subprocess.check_output([sys.executable, "-B", str(benchmark), "--engine", engine,
                                       "--runtime-root", str(runtime), "--model-path", str(model)], timeout=30)
    plan = json.loads(plan_raw)
    assert (plan["engine"], plan["client_image_id"], plan["request_concurrency"], plan["outputs"]) == (
        engine, CLIENT, 16, 1024)
    assert len(plan["commands"]) == 8
    for command, (length, phase, count) in zip(
        plan["commands"], ((n, phase, count) for n in LENGTHS for phase, count in (("warmup", "16"), ("formal", "32")))
    ):
        assert command[:3] == ["docker", "exec", "<CLIENT_CONTAINER>"]
        assert f"/task/configs/aisbench_{engine}_{phase}_{length}.py" in command
        assert command[command.index("--num-prompts") + 1] == count

    installed = publish_manifest(runtime / "datasets/manifest.json", raw)
    print(json.dumps({"manifest_sha256": MANIFEST_SHA256, "manifest_installed": installed,
                      "frozen_dataset_files_verified": 8, "weight_controls_verified": 6,
                      "dry_benchmark_commands_verified": 8, "client_image": CLIENT,
                      "benchmark_started": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    args = parser.parse_args()
    verify(args.runtime.resolve(strict=True), args.model.resolve(strict=True), args.source.resolve(strict=True), args.engine)
