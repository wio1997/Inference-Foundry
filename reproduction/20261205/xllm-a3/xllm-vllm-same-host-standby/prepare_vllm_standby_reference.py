"""Rebind a single-node reference recipe to verified standby assets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat

from verify_vllm_reference_runtime import MANIFEST_SHA256


LAYOUTS = (32768, 65536, 131072, 262144)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify_locks(pool, legacy):
    entries = set()
    for folder, filename in ((pool, "{}"), (legacy, "device-{}.lock")):
        for logical in range(16):
            metadata = (folder / filename.format(logical)).stat()
            assert stat.S_ISREG(metadata.st_mode)
            entries.add((metadata.st_dev, metadata.st_ino))
    assert len(entries) == 32


def prepare(runtime, data_source, model, pool, legacy, engine="vllm"):
    plan = load(runtime / "asset-plan.json")
    controls = plan["model_controls"]
    assert len(controls) == 6
    for name, expected in controls.items():
        assert sha(model / name) == expected, name
    shards = set(load(model / "quant_model_weights.safetensors.index.json")["weight_map"].values())
    assert len(shards) == 142 and all((model / name).is_file() for name in shards)
    verify_locks(pool, legacy)

    manifest = data_source / "manifest.json"
    assert sha(manifest) == MANIFEST_SHA256
    profiles = load(manifest)["profiles"]
    assert len(profiles) == 8
    assert {(row["phase"], row["input_tokens"]) for row in profiles} == {
        (phase, length) for phase in ("warmup", "formal") for length in LAYOUTS
    }
    for row in profiles:
        profile = f'{row["phase"]}_{row["input_tokens"]}'
        name = f'{row["phase"]}_input_{row["input_tokens"]}.jsonl'
        assert row["path"] == f"/task/datasets/{name}"
        original = (data_source / name).resolve(strict=True)
        assert sha(original) == row["sha256"], name
        destination = runtime / "datasets" / name
        if not destination.exists():
            try:
                os.link(original, destination)
            except OSError:
                shutil.copyfile(original, destination)
        assert sha(destination) == row["sha256"], name
        profile_file = runtime / "configs" / f"aisbench_{engine}_{profile}.py"
        compile(profile_file.read_bytes(), profile_file.name, "exec")

    state = runtime / "assets-state.json"
    old = load(state)
    assert old["phase"] == "assets_prepared" and old["datasets_staged"] is True
    old["model"] = str(model)
    tmp = state.with_suffix(".next")
    tmp.write_text(json.dumps(old, indent=2) + "\n")
    tmp.replace(state)
    print(json.dumps({"profiles": list(LAYOUTS), "dataset_files_verified": 8,
                      "dataset_manifest_sha256": sha(manifest), "model_controls_verified": 6,
                      "checkpoint_shards_present": 142, "lock_files_checked_per_namespace": [16, 16],
                      "locks_acquired": False}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data_source", "model", "pool", "legacy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    args = parser.parse_args()
    paths = (args.runtime, args.data_source, args.model, args.pool, args.legacy)
    prepare(*(path.resolve(strict=True) for path in paths), engine=args.engine)


if __name__ == "__main__":
    main()
