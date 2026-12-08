"""Apply the verified DP queue and DSpark context repairs to the fair-budget engine."""

from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link
from relink_pr3011_decode_opportunity import ENGINE_SHA, linkage
from run_dpspark_context_probe import MAIN_OBJECT, SPECULATIVE_OBJECT, WORKER_OBJECT, compile_object


FAIR_ENGINE = "74830667358e2562b98ae571c772f20c924ab0f41823db03571e2510cb869e4c"
FAIR_ARCHIVE = "99dc04b5efc3d9b4538dbed19741499e6f4b0016f243d9a074dd25ce94d044da"
SCHEDULER_OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/scheduler_policy.cpp.o")


def replace_members(archive, objects, output):
    names = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    changed = {obj.name for obj in objects}
    if any(names.count(name) != 1 for name in changed):
        raise ValueError(f"Unexpected archive {archive.name}")
    shutil.copyfile(archive, output)
    subprocess.run(["ar", "rcs", output, *objects], check=True)
    if names != subprocess.check_output(["ar", "t", output], text=True).splitlines():
        raise ValueError(f"Archive member list changed: {archive.name}")
    for name in set(names) - changed:
        if subprocess.check_output(["ar", "p", archive, name]) != subprocess.check_output(["ar", "p", output, name]):
            raise ValueError(f"Unexpected object change: {archive.name}/{name}")
    return len(names) - len(changed)


def verify_queue(build, original_engine, stage, replacements):
    obj = stage / "probe_prefill_dp_deferral.cpp.o"
    compile_object(build, SCHEDULER_OBJECT, stage / "probe_prefill_dp_deferral.cpp", obj)
    args = command(build, original_engine)
    index, = (i for i, value in enumerate(args) if value == MAIN_OBJECT)
    args[index] = str(obj)
    seen = set()
    for index, value in enumerate(args):
        if value.endswith(".a") and (archive := (build / value).resolve()) in replacements:
            args[index] = str(replacements[archive])
            seen.add(archive)
        elif value.startswith(("-Wl,-rpath,", "-Wl,-rpath=")):
            args[index] = value.replace(r"\$ORIGIN", "$ORIGIN")
        elif value.startswith("-Wl,--dependency-file="):
            args[index] = f"-Wl,--dependency-file={stage / 'probe-queue.link.d'}"
    if seen != set(replacements):
        raise ValueError("The CPU probe did not link the candidate archives")
    result = stage / "probe_queue"
    replace_option(args, "-o", result)
    subprocess.run(args, cwd=build, check=True)
    with (stage / "probe_queue.log").open("wb") as log:
        subprocess.run([result], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)


def relink(source, stage):
    build = source / "build/cmake.linux-aarch64-cpython-312"
    original_engine = source / "build/lib.linux-aarch64-cpython-312/xllm/xllm"
    prior = stage / "fair-input"
    if (digest(original_engine) != ENGINE_SHA or digest(prior / "xllm") != FAIR_ENGINE
            or digest(prior / ARCHIVE.name) != FAIR_ARCHIVE):
        raise ValueError("Unexpected prior engine identity")
    probe = json.loads((stage / "probe-receipt.json").read_bytes())
    if (probe["fixture_exit"] != 0 or digest(stage / SPECULATIVE_OBJECT.name) != probe["speculative_object_sha256"]
            or digest(stage / WORKER_OBJECT.name) != probe["worker_object_sha256"]
            or digest(stage / "draft_extend_input.cpp") != probe["speculative_source_sha256"]
            or digest(stage / "llm_worker_impl.cpp") != probe["worker_source_sha256"]
            or digest(stage / "probe_dpspark_context.cpp") != probe["fixture_sha256"]):
        raise ValueError("The DSpark CPU proof did not match the patched inputs")

    scheduler = stage / SCHEDULER_OBJECT.name
    compile_object(build, SCHEDULER_OBJECT, stage / "scheduler_policy.cpp", scheduler)
    policies = {
        (build / ARCHIVE).resolve(strict=True): (prior / ARCHIVE.name, scheduler),
        (build / "xllm/core/framework/speculative/libspeculative.a").resolve(strict=True): (None, stage / SPECULATIVE_OBJECT.name),
        (build / "xllm/core/runtime/libruntime.a").resolve(strict=True): (None, stage / WORKER_OBJECT.name),
    }
    replacements = {}
    unchanged = defaultdict(int)
    for reference, (baseline, obj) in policies.items():
        output = stage / reference.name
        unchanged[reference.name] = replace_members(baseline or reference, [obj], output)
        replacements[reference] = output

    verify_queue(build, original_engine, stage, replacements)
    candidate = stage / "xllm"
    link(build, original_engine, replacements, candidate)
    dependencies, paths, exports = linkage(candidate)
    old_dependencies, old_paths, old_exports = linkage(original_engine)
    if dependencies != old_dependencies or paths != old_paths or not set(old_exports).issubset(exports):
        raise ValueError("The repair removed an interface or changed library resolution")
    return {
        "engine_sha256": digest(candidate), "previous_engine_sha256": FAIR_ENGINE,
        "existing_exports_preserved": True,
        "retained_archive_members": dict(unchanged),
        "archive_sha256": {p.name: digest(q) for p, q in replacements.items()},
        "speculative_probe_sha256": digest(stage / "probe_context.log"),
        "queue_probe_sha256": digest(stage / "probe_queue.log"),
        "cpu_probes_passed": True,
    }


if __name__ == "__main__":
    print(json.dumps(relink(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:])), indent=2))
