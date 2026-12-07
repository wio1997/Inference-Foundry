"""Relink cache objects while retaining the scheduler from the measured ACL engine."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option


ARCHIVES = {
    "options.cpp.o": Path("xllm/core/common/libcommon.a"),
    "worker_impl.cpp.o": Path("xllm/core/runtime/libruntime.a"),
    "kv_cache_estimation.cpp.o": Path("xllm/core/kv_cache/libkv_cache_estimation.a"),
    "deepseek_v4_kv_cache_impl.cpp.o": Path("xllm/core/kv_cache/libkv_cache.a"),
}


def link(build, target, replacements, engine):
    args = command(build, target)
    linked = set()
    for index, token in enumerate(args):
        if token.endswith(".a") and (archive := (build / token).resolve()) in replacements:
            args[index] = str(replacements[archive])
            linked.add(archive)
        elif token.startswith("-Wl,--dependency-file="):
            args[index] = f"-Wl,--dependency-file={engine.with_suffix('.link.d')}"
        elif token.startswith(("-Wl,-rpath,", "-Wl,-rpath=")):
            args[index] = token.replace(r"\$ORIGIN", "$ORIGIN")
    if linked != set(replacements):
        raise ValueError(f"Replacement archives omitted by link: {set(replacements) - linked}")
    replace_option(args, "-o", engine)
    subprocess.run(args, cwd=build, check=True)


def run(build, target, scheduler, stage, expected_engine):
    with (stage / "compile.jsonl").open() as records:
        compiled = json.loads(list(records)[-1])["objects"]
    recorded_objects = {Path(record["original_target"]).name: record["object_sha256"] for record in compiled}
    if recorded_objects.keys() != ARCHIVES.keys() or (stage / "compile.exit").read_text().strip() != "0":
        raise ValueError("Compiled object receipt is incomplete")
    prior = json.loads((scheduler / "engine-build.json").read_text())
    if prior["engine_sha256"] != expected_engine or digest(scheduler / "xllm") != expected_engine:
        raise ValueError("The scheduler overlay does not match the measured engine")
    if digest(target) != prior["working_acl_baseline_sha256"]:
        raise ValueError("The cached link target is not the measured engine's ancestor")
    scheduler_archive = scheduler / ARCHIVE.name
    if digest(scheduler_archive) != prior["scheduler_archive_sha256"]:
        raise ValueError("The measured scheduler archive differs from its receipt")
    linked = stage / "linked"
    linked.mkdir(exist_ok=False)
    replacements = {(build / ARCHIVE).resolve(strict=True): scheduler_archive}
    baseline = linked / "baseline-xllm"
    link(build, target, replacements, baseline)
    if (baseline_digest := digest(baseline)) != expected_engine:
        raise ValueError(f"Replayed baseline link yielded {baseline_digest}, expected {expected_engine}")
    receipt = {}
    for name, relative in ARCHIVES.items():
        original = (build / relative).resolve(strict=True)
        obj = stage / "objects" / name
        if digest(obj) != recorded_objects[name]:
            raise ValueError(f"Compiled object digest mismatch: {name}")
        initial = subprocess.check_output(["ar", "t", original], text=True).splitlines()
        if initial.count(name) != 1:
            raise ValueError(f"Expected exactly one archived {name}")
        archive = linked / original.name
        shutil.copyfile(original, archive)
        subprocess.run(["ar", "rcs", archive, obj], check=True)
        if subprocess.check_output(["ar", "t", archive], text=True).splitlines() != initial:
            raise ValueError(f"Unintended archive member changes: {archive.name}")
        replacements[original] = archive
        receipt[archive.name] = {"old_sha256": digest(original), "new_sha256": digest(archive), "replaced": name}
    engine = linked / "xllm"
    link(build, target, replacements, engine)
    dynamic = subprocess.check_output(["readelf", "-d", engine], text=True)
    if "$ORIGIN" not in dynamic or r"\$ORIGIN" in dynamic:
        raise ValueError("Expected a literal origin-relative runtime path")
    print(json.dumps({"baseline_engine_sha256": baseline_digest, "engine_sha256": digest(engine),
                      "scheduler_archive_sha256": prior["scheduler_archive_sha256"], "archives": receipt}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "scheduler", "stage"):
        parser.add_argument(name, type=Path)
    parser.add_argument("expected_engine")
    args = parser.parse_args()
    run(args.build, args.target, args.scheduler, args.stage, args.expected_engine)
