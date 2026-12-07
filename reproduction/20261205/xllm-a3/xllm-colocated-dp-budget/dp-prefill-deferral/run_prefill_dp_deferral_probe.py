"""Run the same real scheduler fixture against the original and patched ARM64 objects."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option


POLICY_OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/scheduler_policy.cpp.o")
MAIN_OBJECT = "xllm/CMakeFiles/xllm.dir/xllm.cpp.o"


def compile_object(build, original_source, replacement_source, output):
    args = command(build, POLICY_OBJECT)
    source_index, = (i for i, arg in enumerate(args) if arg == str(original_source))
    args[source_index] = str(replacement_source)
    replace_option(args, "-o", output)
    if "-MF" in args:
        replace_option(args, "-MF", output.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)


def link_probe(build, target, output, object_path, archive_path):
    args = command(build, target)
    main_index, = (i for i, arg in enumerate(args) if arg == MAIN_OBJECT)
    args[main_index] = str(object_path)
    original_archive = (build / ARCHIVE).resolve()
    archive_indices = [i for i, arg in enumerate(args)
                       if arg.endswith("/libscheduler.a") and (build / arg).resolve() == original_archive]
    assert archive_indices
    for i in archive_indices:
        args[i] = str(archive_path)
    args = [
        f"-Wl,--dependency-file={output.with_suffix('.link.d')}"
        if arg.startswith("-Wl,--dependency-file=") else
        arg.replace(r"\$ORIGIN", "$ORIGIN")
        if arg.startswith(("-Wl,-rpath,", "-Wl,-rpath=")) else arg
        for arg in args
    ]
    replace_option(args, "-o", output)
    subprocess.run(args, cwd=build, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("original_source", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    base_archive = (args.build / ARCHIVE).resolve()
    before_archive = digest(base_archive)
    patched_source = stage / "scheduler_policy.cpp"
    changed_policy = stage / POLICY_OBJECT.name
    probe_object = stage / "probe_prefill_dp_deferral.cpp.o"
    compile_object(args.build, args.original_source, stage / "probe_prefill_dp_deferral.cpp", probe_object)
    compile_object(args.build, args.original_source, patched_source, changed_policy)

    updated_archive = stage / ARCHIVE.name
    shutil.copyfile(base_archive, updated_archive)
    subprocess.run(["ar", "rcs", updated_archive, changed_policy], check=True)
    members = subprocess.check_output(["ar", "t", updated_archive], text=True).splitlines()
    assert members.count(POLICY_OBJECT.name) == 1

    codes = {}
    for name, library in (("original", base_archive), ("patched", updated_archive)):
        executable = stage / f"probe_{name}"
        link_probe(args.build, args.target, executable, probe_object, library)
        with (stage / f"probe_{name}.log").open("wb") as log:
            codes[name] = subprocess.run([executable], stdout=log, stderr=subprocess.STDOUT,
                                         check=False, timeout=120).returncode
    assert digest(base_archive) == before_archive
    receipt = {"original_policy_sha256": digest(args.original_source),
               "patched_policy_sha256": digest(patched_source),
               "fixture_sha256": digest(stage / "probe_prefill_dp_deferral.cpp"),
               "probe_exit": codes, "source_archive_unchanged": True}
    (stage / "probe-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    assert codes == {"original": 1, "patched": 0}, codes


if __name__ == "__main__":
    main()
