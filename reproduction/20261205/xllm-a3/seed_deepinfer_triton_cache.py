#!/usr/bin/env python3
"""Copy a completed same-host DeepInfer campaign's Triton cache for a steady rerun."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def seed(previous, model, out, image, utilization):
    scope_path = previous / "aisbench/measurement_scope.json"
    scope = json.loads(scope_path.read_bytes())
    host = hashlib.sha256(f"TASK-18:{socket.gethostname()}".encode()).hexdigest()
    model_hash = digest(model / "quant_model_weights.safetensors.index.json")
    expected = ("deepinfer", "pr285", image, host, model_hash)
    keys = ("engine", "deepinfer_revision", "image_id", "host_id", "model_index_sha256")
    if tuple(scope.get(key) for key in keys) != expected:
        raise ValueError("Triton cache source differs in host, model, image or framework")
    if (previous / "gpu-memory-utilization.txt").read_text().strip() != utilization:
        raise ValueError("Triton cache source uses a different memory configuration")
    source = previous / "triton"
    target = out / "triton"
    target.mkdir()
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("A Triton cache entry points outside its generated files")
        if not path.is_file() or path.suffix == ".lock":
            continue
        name = path.relative_to(source)
        copy = target / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
        files[str(name)] = digest(copy)
    if not any(name.endswith(".npubin") for name in files):
        raise ValueError("No compiled Ascend Triton binaries in the seed")
    (out / "triton-seed.json").write_text(json.dumps({
        "source_run": previous.name,
        "measurement_scope_sha256": digest(scope_path),
        "source_engine_image": image,
        "model_index_sha256": model_hash,
        "files_sha256": files,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "model", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("image")
    parser.add_argument("utilization")
    args = parser.parse_args()
    seed(args.previous, args.model, args.out, args.image, args.utilization)
