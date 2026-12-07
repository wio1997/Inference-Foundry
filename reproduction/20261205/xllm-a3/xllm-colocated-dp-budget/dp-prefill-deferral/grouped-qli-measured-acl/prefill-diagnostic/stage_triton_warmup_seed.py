"""Reuse only the Triton artifacts written by a measured xLLM warmup."""

import argparse
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
import shlex
import tempfile


SUFFIXES = {".json", ".npubin", ".so", ".ttadapter", ".ttir"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def runtime_identity(runtime, image, indexer):
    manifest = runtime / "runtime.sha256"
    data = manifest.read_bytes()
    expected_engine, = [row.split()[0] for row in data.decode().splitlines() if row.split()[-1] == "xllm"]
    return {"runtime_manifest_sha256": digest(data), "engine_sha256": expected_engine,
            "image": image, "indexer_cache_dtype": indexer, "architecture": platform.machine()}


def safe_artifact(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or ".." in path.parts or len(path.parts) != 4
            or path.parts[:2] != ("cache", "triton") or path.suffix not in SUFFIXES):
        raise ValueError(f"Expected a regular Triton artifact, got {name}")
    return path


def copy_seed(run, receipt, runtime, output):
    claimed = read(receipt)
    scope = read(run / "aisbench/measurement_scope.json")
    request = claimed["request"]
    if (scope["engine"] != "xllm" or request["phase"] != "warmup" or request["successful"] != 16
            or not request["exact_actual_inputs_match_shared_dataset"]
            or not claimed["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("Expected a complete cold xLLM warmup with exact inputs")
    flags = shlex.split((run / "rank-0.argv").read_text())
    dtype, = (arg.split("=", 1)[1] for arg in flags if arg.startswith("--indexer_cache_dtype="))
    identity = runtime_identity(runtime, scope["image_id"], dtype)
    if (run / "build.sha256").read_text().split()[0] != identity["engine_sha256"]:
        raise ValueError("Seed source did not execute the expected binary")
    files = sorted({safe_artifact(x) for x in claimed["changed_compile_artifacts"]})
    if not files:
        raise ValueError("This warmup has no retained compile artifacts")
    groups = {}
    output.mkdir(exist_ok=False)
    for rel in files:
        path = run / rel
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Not a regular measured artifact: {rel}")
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        if path.name.startswith("__grp__"):
            raw_map = json.loads(data)["child_paths"]
            children = {}
            for name, value in raw_map.items():
                dest = Path(value)
                if (not dest.is_absolute() or dest.resolve().parent != path.parent.resolve()
                        or dest.name != name or rel.parent / name not in files):
                    raise ValueError(f"Group file has a member outside the measured cache: {rel}")
                children[name] = str(rel.parent / name)
            groups[str(rel)] = children
    result = {"identity": identity, "warmup_validation_sha256": digest(receipt.read_bytes()),
              "warmup_input_tokens": request["input_tokens"],
              "files": {str(rel): digest((output / rel).read_bytes()) for rel in files},
              "group_member_paths": groups}
    (output / "seed-manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def materialize(seed, runtime, image, indexer, run):
    record = read(seed / "seed-manifest.json")
    if record["identity"] != runtime_identity(runtime, image, indexer):
        raise ValueError("Seed identity differs from the requested runtime")
    root = run / "cache"
    root.mkdir(exist_ok=True)
    target = root / "triton"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".seed-", dir=root) as scratch:
        prepared = Path(scratch) / "triton"
        for name, expected in record["files"].items():
            rel = safe_artifact(name)
            src = seed / rel
            if not src.is_file() or src.is_symlink():
                raise ValueError(f"Missing seed artifact: {name}")
            data = src.read_bytes()
            if digest(data) != expected:
                raise ValueError(f"Seed artifact digest mismatch: {name}")
            output = prepared.joinpath(*rel.parts[2:])
            output.parent.mkdir(parents=True, exist_ok=True)
            children = record["group_member_paths"].get(name)
            if children is not None:
                block = json.loads(data)
                paths = {}
                for child, original in children.items():
                    member = safe_artifact(original)
                    if member.parent != rel.parent or member.name != child or original not in record["files"]:
                        raise ValueError(f"Invalid relocated child: {child}")
                    paths[child] = str(run / member)
                block["child_paths"] = paths
                output.write_text(json.dumps(block))
            else:
                output.write_bytes(data)
        prepared.rename(target)
    return {"files": len(record["files"]), "groups_relocated": len(record["group_member_paths"])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    seal = commands.add_parser("seal")
    for name in ("run", "receipt", "runtime", "output"):
        seal.add_argument(name, type=Path)
    apply = commands.add_parser("apply")
    for name in ("seed", "runtime", "run"):
        apply.add_argument(name, type=Path)
    apply.add_argument("--image", required=True)
    apply.add_argument("--indexer", required=True)
    args = cli.parse_args()
    if args.action == "seal":
        result = copy_seed(args.run.resolve(strict=True), args.receipt.resolve(strict=True),
                           args.runtime.resolve(strict=True), args.output.resolve())
    else:
        result = materialize(args.seed.resolve(strict=True), args.runtime.resolve(strict=True),
                             args.image, args.indexer, args.run.resolve(strict=True))
    print(json.dumps(result, indent=2))
