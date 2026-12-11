"""Rebind the accepted cold-64K candidate and its verified seed to the main host."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile


BUNDLE_SHA = "d43d8ef0277a4c16b1b32167f28ab281eb6961945ac542b7846a96f0f3645a64"
DATA_SHA = {
    "formal_input_65536.jsonl": "bd1d5cd03da3c898d1fc13f015d375e59384ba3390538489a9b5fcbe70e4129d",
    "warmup_input_65536.jsonl": "bac311470e58e8cde1ce78f6218a5ee15e1cd3f5b9260bed9754ba50052b93bd",
}


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def bind_seed(stage, root, engram):
    source = stage / "runtime/source-runtime.sha256"
    seed = stage / "triton-seed/seed-manifest.json"
    record = json.loads(seed.read_bytes())
    assert record["identity"]["runtime_manifest_sha256"] == digest(source)
    assert record["identity"]["architecture"] == "aarch64"
    assert record["identity"]["image"] == "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"

    package = root / "reference-images/xllm-a3-pr3011"
    rebound = [("xllm", package / "package/xllm/xllm"),
               (str(package / "package-files.sha256"), package / "package-files.sha256"),
               (str(engram), engram),
               (str(root / "launch_xllm_pr2844_ranks.sh"), root / "launch_xllm_pr2844_ranks.sh")]
    for name in ("deepseek_v41.py", "dynamic-swa/prefill_swa.py", "dynamic-swa/private_swa.py"):
        rebound.append((name, stage / name))

    src_hashes = [line.split()[0] for line in source.read_text().splitlines()]
    dst_hashes = [digest(filepath) for _, filepath in rebound]
    assert src_hashes == dst_hashes and dst_hashes[0] == record["identity"]["engine_sha256"]
    runtime = stage / "runtime/runtime.sha256"
    with runtime.open("x") as target:
        target.write("".join(f"{pin}  {name}\n" for pin, (name, _) in zip(dst_hashes, rebound)))
    old_sha = record["identity"]["runtime_manifest_sha256"]
    record["identity"]["runtime_manifest_sha256"] = digest(runtime)
    ready = seed.with_suffix(".rebinding")
    with ready.open("x") as target:
        target.write(json.dumps(record, indent=2) + "\n")
    ready.replace(seed)
    return {"original_runtime_manifest_sha256": old_sha, "verified_main_runtime_manifest_sha256": digest(runtime),
            "unchanged_runtime_input_hashes": dst_hashes, "retained_triton_artifacts": len(record["files"])}


def stage_bundle(bundle, stage, root):
    assert digest(bundle) == BUNDLE_SHA
    assert stage.parent == root and stage.name.startswith("pr3011-cold-tier.")
    assert all(digest(root / "datasets-verified" / name) == value for name, value in DATA_SHA.items())
    with tarfile.open(bundle, "r:gz") as source:
        members = source.getmembers()
        assert all((stage / member.name).resolve().is_relative_to(stage)
                   and (member.isdir() or member.isfile()) for member in members)
        source.extractall(stage, members)
    runner = root / f"run-pinned-dynamic-main-{stage.name.rsplit('.', 1)[-1]}.sh"
    with runner.open("xb") as target:
        target.write((stage / "run_xllm_cann93_bench.sh").read_bytes())
    (stage / "runtime/runtime.sha256").rename(stage / "runtime/source-runtime.sha256")
    trial = (stage / "run_cold64_dynamic_swa.sh").read_text()
    marker = 'unset TASK18_XLLM_PR3011_TRITON_SEED TASK18_XLLM_PR3011_KV_HEADROOM\n'
    assert trial.count(marker) == 1
    trial = trial.replace(marker, marker + '''[[ -z "$source_run" ]]
python3 -B prepare_xllm_cold64_mainhost_replay.py seed "$stage" "$root" "$engram" >portable-seed-binding.json
export TASK18_XLLM_PR3011_TRITON_SEED="$stage"
''', 1)
    target = stage / "run_cold64_dynamic_swa_mainhost.sh"
    with target.open("x") as build:
        build.write(trial)
    (stage / "runner.path").write_text(str(runner) + "\n")
    return {"bundle_sha256": BUNDLE_SHA, "frozen_inputs_sha256": DATA_SHA, "runner_sha256": digest(runner),
            "adapted_launcher_sha256": digest(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, names in (("stage", ("bundle", "stage", "root")), ("seed", ("stage", "root", "engram"))):
        child = commands.add_parser(action)
        for name in names:
            child.add_argument(name, type=lambda path: Path(path).resolve(strict=True))
    args = parser.parse_args()
    result = stage_bundle(args.bundle, args.stage, args.root) if args.action == "stage" else bind_seed(args.stage, args.root, args.engram)
    print(json.dumps(result, indent=2, allow_nan=False))
