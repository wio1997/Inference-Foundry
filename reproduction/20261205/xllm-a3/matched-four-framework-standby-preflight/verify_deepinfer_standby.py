"""Relocate the verified ARM64 DeepInfer package onto a matched standby host."""

import argparse
import json
import os
from pathlib import Path
import shutil

from prepare_vllm_standby_reference import verify_locks
from verify_vllm_reference_runtime import MANIFEST_SHA256, digest


def relocate(work, old):
    _, separator, relative = old.partition("/deepinfer-pr285/")
    assert separator
    path = (work / relative).resolve(strict=True)
    path.relative_to(work)
    return path


def rewrite(path, text):
    candidate = path.with_name(path.name + ".next")
    candidate.write_text(text)
    candidate.replace(path)


def restore_pointer(work, filename):
    path = relocate(work, filename.read_text().strip())
    rewrite(filename, str(path) + "\n")
    return path


def restore_manifest(work, manifest):
    rows = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    entries = [(sha, relocate(work, name)) for sha, name in rows]
    assert entries
    for expected, path in entries:
        assert digest(path) == expected, path.name
    rewrite(manifest, "".join(f"{expected}  {path}\n" for expected, path in entries))
    return len(entries)


def verify(root, model, source, recipe, pool, legacy):
    work = root / "deepinfer-pr285"
    host = restore_pointer(work, work / "host-runtime-moe-layout-ready.txt")
    flash = restore_pointer(work, work / "flashmla-runtime-ready.txt")
    deps = restore_pointer(work, work / "python-deps-ready.txt")
    provider = restore_pointer(work, root / "log/active-deepinfer-pr285-provider-binding-build.txt")
    assert (host / "cpu-import.json").is_file() and (provider / "provider-abi-registration.json").is_file()
    assert (flash / "flash_mla/flash_mla_interface.py").is_file() and (deps / "tile_kernels/__init__.py").is_file()
    provider_files = restore_manifest(work, provider / "operator-archives.sha256")
    model_overlay_files = restore_manifest(work, host / "moe-layout.sha256")
    assert digest(host / "source/deepinfer/model_executor/layers/attention_backend.py") == (
        "c004359ce87b873facb6d6c7e90f566c42cbc05668176546ceee5db4b6f4e8dd")

    manifest = source / "manifest.json"
    assert digest(manifest) == MANIFEST_SHA256
    data = json.loads(manifest.read_bytes())
    for rel, expected in data["tokenizer_hashes"].items():
        assert digest(model / rel) == expected
    index = model / "quant_model_weights.safetensors.index.json"
    assert digest(index) == "c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2"
    shards = set(json.loads(index.read_bytes())["weight_map"].values())
    assert len(shards) == 142 and all((model / name).is_file() for name in shards)
    controls = json.loads((recipe / "asset-plan.json").read_bytes())["model_controls"]
    assert len(controls) == 6 and all(digest(model / rel) == expected for rel, expected in controls.items())

    existing = list((root / "log").glob("deepinfer-packed-peer-bundle.*/datasets.sha256"))
    assert len(existing) == 1
    expected = {name.removeprefix("./"): sha for sha, name in
                (line.split("  ", 1) for line in existing[0].read_text().splitlines())}
    assert len(data["profiles"]) == len(expected) == 8
    target = root / "datasets-verified"
    target.mkdir(exist_ok=True)
    for profile in data["profiles"]:
        phase, length = profile["phase"], profile["input_tokens"]
        name = f"{phase}_input_{length}.jsonl"
        assert profile["sha256"] == expected[name] and digest(source / name) == expected[name]
        dest = target / name
        try:
            os.link(source / name, dest)
        except OSError:
            shutil.copyfile(source / name, dest)
        assert digest(dest) == expected[name]
        config = root / "aisbench-deepinfer-configs" / f"aisbench_deepinfer_{phase}_{length}.py"
        compile(config.read_bytes(), config.name, "exec")
    verify_locks(pool, legacy)
    launcher, = (root / "log").glob("deepinfer-packed-service.*/run_deepinfer_pr285_single.sh")
    manifest = {
        "provider_files_verified": provider_files, "model_overlay_files_verified": model_overlay_files,
        "model_controls_verified": 6, "checkpoint_shards_present": 142,
        "frozen_dataset_files_verified": 8, "aisbench_configs_checked": 8,
        "runtime_launcher_sha256": digest(launcher), "lock_files_checked_per_namespace": [16, 16],
        "locks_acquired": False, "benchmark_started": False,
    }
    rewrite(root / "standby-launcher.path", str(launcher) + "\n")
    for filename, value in (("model.path", model), ("pool.path", pool), ("legacy.path", legacy)):
        rewrite(root / filename, str(value) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for input_name in ("root", "model", "dataset_source", "reference_recipe", "pool", "legacy"):
        p.add_argument(input_name, type=Path)
    args = p.parse_args()
    verify(*(path.resolve(strict=True) for path in vars(args).values()))


if __name__ == "__main__":
    main()
