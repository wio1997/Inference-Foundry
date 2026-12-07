"""Validate and relocate the pinned xLLM Ascend profile on a second node."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ENGINE = "a401cad22a868e2cb74a254b771487644f8ba435f54760beef63b40d14cd55ec"
ORIGINAL_ENGINE = "9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc"
RUNTIME = "ac329a4107d19e92e95c42517aeb8bad89d451716f6c75157af479af97f3bbd3"
DATASET = "996f6296016c9736c87d4cd76c659a973fde0ac469fc3142ad4df9a291d63c2e"
REVISION = "2437a395e2840fe7bed127babf34f5817d3fe5d6"


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def one(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one artifact for {pattern}")
    return paths[0]


def prepare(root, model):
    control = json.loads((root / "model-controls.json").read_bytes())
    assert len(control["hashes"]) == 6
    for name, expected in control["hashes"].items():
        if digest(model / name) != expected:
            raise ValueError(f"The checkpoint control changed: {name}")
    index, = [name for name in control["hashes"] if name.endswith(".safetensors.index.json")]
    shards = set(json.loads((model / index).read_bytes())["weight_map"].values())
    assert shards == set(control["shard_names"]) and len(shards) == 142
    assert all((model / shard).is_file() and (model / shard).stat().st_size > 0 for shard in shards)
    assert (root / "log/data-contract.exit").read_text().strip() == "0"
    dataset = root / "datasets-verified/warmup_input_32768.jsonl"
    assert digest(dataset) == DATASET
    trial = one(root / "log", "v41-acl-candidate.portable.*")
    capsule = one(root, "paged-capsule.shared-prefill.*")
    diagnostic = one(root / "log", "xllm-ascend-decode-diagnostic.*")
    source = trial / "source"
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == REVISION
    package = one(source / "build", "lib.linux-aarch64-*")
    assert digest(package / "xllm/xllm") == ORIGINAL_ENGINE
    assert digest(capsule / "xllm") == ENGINE and digest(capsule / "runtime.sha256") == RUNTIME
    subprocess.run(["sha256sum", "--check", "--quiet", "runtime.sha256"], cwd=capsule, check=True)
    assert (trial / "build.exit").read_text().strip() == "0"
    assert (trial / "engine.sha256").read_text().strip() == ORIGINAL_ENGINE
    for row in (diagnostic / "preparation.sha256").read_text().splitlines():
        expected, filename = row.split()
        if filename != "queue-profile.sh":
            assert digest(diagnostic / filename) == expected
    collector = diagnostic / "collect_xllm_decode_profile.py"
    text = collector.read_text()
    assert text.count("OUTPUT_LIMIT = 512") == 1
    collector.write_text(text.replace("OUTPUT_LIMIT = 512", "OUTPUT_LIMIT = 1024"))
    compile(collector.read_text(), collector.name, "exec")
    (trial / "package-ready.txt").write_text(str(package) + "\n")
    (root / "model.path").write_text(str(model) + "\n")
    (root / "trial.path").write_text(str(trial) + "\n")
    (root / "capsule.path").write_text(str(capsule) + "\n")
    (root / "diagnostic.path").write_text(str(diagnostic) + "\n")
    return {
        "checkpoint_parts": len(shards), "engine_sha256": ENGINE,
        "runtime_sha256": RUNTIME, "dataset_sha256": DATASET, "source_revision": REVISION,
        "capture_program_sha256": digest(collector), "output_limit": 1024,
        "scope": "Isolated native Ascend capture, excluded from formal scoring.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("model", type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.root.resolve(strict=True), args.model.resolve(strict=True)), indent=2))
