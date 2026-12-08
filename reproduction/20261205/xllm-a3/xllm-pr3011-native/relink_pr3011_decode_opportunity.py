"""Relink the pinned PR #3011 engine with the verified exclusive Decode policy."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link


ENGINE_SHA = "19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda"
ARCHIVE_SHA = "91d6179e05022d67896713076b0e34d7eb4de2db203358271cc1c4cac69289b6"
ORIGINAL_SHA = "7257b118e3b1c178a79fa5b239b4bad6ce98aeb72dc9d021f020bc18c82c2ca3"
POLICY_SHA = "4cdd711ff79b89f931cdadd0b000fe0eccee6f51bd5579b863e8670dfd38c390"
OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/prefill_first_policy.cpp.o")


def linkage(path):
    dynamic = subprocess.check_output(["readelf", "-d", str(path)], text=True)
    needed = sorted(line.strip().partition("[")[2] for line in dynamic.splitlines() if "(NEEDED)" in line)
    search = sorted(line.strip().partition("[")[2] for line in dynamic.splitlines()
                    if "(RPATH)" in line or "(RUNPATH)" in line)
    symbols = subprocess.check_output(["nm", "-D", "-P", str(path)], text=True)
    exports = sorted(tuple(line.split()[:2]) for line in symbols.splitlines() if line.strip())
    return needed, search, exports


def build_candidate(source, stage):
    build = source / "build/cmake.linux-aarch64-cpython-312"
    target = source / "build/lib.linux-aarch64-cpython-312/xllm/xllm"
    original = source / "xllm/core/scheduler/prefill_first_policy.cpp"
    policy = stage / "prefill_first_policy.cpp"
    archive = (build / ARCHIVE).resolve(strict=True)
    for path, expected in ((target, ENGINE_SHA), (archive, ARCHIVE_SHA), (original, ORIGINAL_SHA),
                           (policy, POLICY_SHA)):
        if digest(path) != expected:
            raise ValueError(f"Pinned #3011 input changed: {path.name}")

    baseline = stage / "baseline-xllm"
    link(build, target, {}, baseline)
    replay_sha = digest(baseline)
    if linkage(target) != linkage(baseline):
        raise ValueError("The replayed engine changed its dependency or dynamic symbol interface")

    obj = stage / OBJECT.name
    args = command(build, OBJECT)
    index, = [i for i, value in enumerate(args) if value == str(original)]
    args[index] = str(policy)
    replace_option(args, "-o", obj)
    if "-MF" in args:
        replace_option(args, "-MF", obj.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)

    changed = stage / archive.name
    names = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    if names.count(obj.name) != 1:
        raise ValueError("Expected one PrefillFirstPolicy object in the old archive")
    shutil.copyfile(archive, changed)
    subprocess.run(["ar", "rcs", changed, obj], check=True)
    if subprocess.check_output(["ar", "t", changed], text=True).splitlines() != names:
        raise ValueError("The scheduler archive member list changed")
    for name in names:
        if name != obj.name:
            before = subprocess.check_output(["ar", "p", archive, name])
            after = subprocess.check_output(["ar", "p", changed, name])
            if before != after:
                raise ValueError(f"An unrelated scheduler object changed: {name}")

    engine = stage / "xllm"
    link(build, target, {archive: changed}, engine)
    elf = subprocess.check_output(["readelf", "-h", str(engine)], text=True)
    dynamic = subprocess.check_output(["readelf", "-d", str(engine)], text=True)
    if "AArch64" not in elf or "$ORIGIN" not in dynamic or r"\$ORIGIN" in dynamic:
        raise ValueError("Expected the AArch64 executable and original relative library resolution")
    subprocess.run(["grep", "-aFq", "Colocated exclusive Decode opportunity after Prefill", engine], check=True)
    return {
        "baseline_engine_sha256": ENGINE_SHA,
        "baseline_replayed_engine_sha256": replay_sha,
        "baseline_link_byte_identical": replay_sha == ENGINE_SHA,
        "baseline_library_and_symbol_interface_reproduced": True,
        "isolated_runtime_comparison": "Use the same candidate executable with the Decode opportunity flag off and on.",
        "candidate_engine_sha256": digest(engine),
        "candidate_source_sha256": POLICY_SHA,
        "candidate_object_sha256": digest(obj),
        "candidate_scheduler_sha256": digest(changed),
        "unrelated_scheduler_members_unchanged": len(names) - 1,
    }


if __name__ == "__main__":
    print(json.dumps(build_candidate(*(Path(p).resolve(strict=True) for p in sys.argv[1:])), indent=2))
