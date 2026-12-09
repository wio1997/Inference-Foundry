"""Replace only the Prefill probe object in the qualified A3 scheduler archive."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link
from prepare_cold256_prefill_probe import BASE_SHA
from prepare_cold32_prefill_probe import prepare
from relink_pr3011_decode_opportunity import linkage


ENGINE_SHA = "824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633"
SCHEDULER_SHA = "cd953e26116e1b5ab0d8d7e9dd21bdf092ca0779727fbc0b6c20c5ce4674b2a7"
OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/scheduler_policy.cpp.o")


def archive_members(archive):
    return subprocess.check_output(["ar", "t", str(archive)], text=True).splitlines()


def relink(parent, stage):
    source = parent / "source"
    build = source / "build/cmake.linux-aarch64-cpython-312"
    target = source / "build/lib.linux-aarch64-cpython-312/xllm/xllm"
    original_source = source / "xllm/core/scheduler/scheduler_policy.cpp"
    baseline = parent / "xllm"
    scheduler = parent / "libscheduler.a"
    if (digest(baseline), digest(scheduler), digest(original_source)) != (ENGINE_SHA, SCHEDULER_SHA, BASE_SHA):
        raise ValueError("An input differs from the scheduler and engine used by the qualified decode-opportunity engine")

    patched = stage / original_source.name
    source_sha = prepare(original_source, patched, stage / "prepare_cold256_prefill_probe.py")
    rank_spread = stage / "prepare_xllm_prefill_rank_spread.py"
    if rank_spread.is_file():
        from runpy import run_path

        source_sha = run_path(str(rank_spread))["prepare_after_trace"](patched)
    compiled = stage / OBJECT.name
    args = command(build, OBJECT)
    index, = [i for i, value in enumerate(args) if value == str(original_source)]
    args[index] = str(patched)
    replace_option(args, "-o", compiled)
    if "-MF" in args:
        replace_option(args, "-MF", compiled.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)

    changed = stage / scheduler.name
    members = archive_members(scheduler)
    if members.count(compiled.name) != 1:
        raise ValueError("Expected exactly one SchedulerPolicy object")
    shutil.copyfile(scheduler, changed)
    subprocess.run(["ar", "rcs", str(changed), str(compiled)], check=True)
    if members != archive_members(changed):
        raise ValueError("Archive order differs from the qualified scheduler")
    for name in members:
        if name != compiled.name and (
            subprocess.check_output(["ar", "p", str(scheduler), name])
            != subprocess.check_output(["ar", "p", str(changed), name])
        ):
            raise ValueError(f"An unrelated scheduler object changed: {name}")

    engine = stage / "xllm"
    link(build, target, {(build / ARCHIVE).resolve(strict=True): changed}, engine)
    header = subprocess.check_output(["readelf", "-h", str(engine)], text=True)
    if "AArch64" not in header or linkage(engine) != linkage(baseline):
        raise ValueError("The AArch64 engine dependency or dynamic symbol interface changed")
    for message in ("Colocated exclusive Decode opportunity after Prefill", "[cold32_prefill_trace]"):
        subprocess.run(["grep", "-aFq", message, str(engine)], check=True)
    return {
        "baseline_engine_sha256": ENGINE_SHA,
        "baseline_scheduler_sha256": SCHEDULER_SHA,
        "diagnostic_source_sha256": source_sha,
        "diagnostic_object_sha256": digest(compiled),
        "diagnostic_scheduler_sha256": digest(changed),
        "diagnostic_engine_sha256": digest(engine),
        "unchanged_scheduler_members": len(members) - 1,
        "baseline_dependencies_rpaths_and_dynamic_symbols_unchanged": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(relink(args.parent.resolve(strict=True), args.stage.resolve(strict=True)), indent=2))
