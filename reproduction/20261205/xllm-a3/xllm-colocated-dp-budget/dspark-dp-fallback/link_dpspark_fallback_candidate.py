"""Link the verified DSpark fallback objects and the tested Prefill queue fix."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from run_dpspark_context_probe import SPECULATIVE_OBJECT, WORKER_OBJECT


def replace_member(archive, obj, destination):
    shutil.copyfile(archive, destination)
    subprocess.run(["ar", "rcs", destination, obj], check=True)
    members = subprocess.check_output(["ar", "t", destination], text=True).splitlines()
    assert members.count(obj.name) == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe = json.loads((args.probe / "probe-receipt.json").read_text())
    scheduler = json.loads((args.scheduler / "engine-build.json").read_text())
    assert probe["fixture_exit"] == 0
    scheduler_archive = args.scheduler / ARCHIVE.name
    assert scheduler["scheduler_archive_sha256"] == digest(scheduler_archive)
    replacements = {(args.build / ARCHIVE).resolve(): scheduler_archive}
    for folder, name, obj, recorded in (
        ("framework/speculative", "libspeculative.a", SPECULATIVE_OBJECT, "speculative_object_sha256"),
        ("runtime", "libruntime.a", WORKER_OBJECT, "worker_object_sha256"),
    ):
        source = (args.build / "xllm/core" / folder / name).resolve(strict=True)
        replacement = args.output / name
        changed = args.probe / obj.name
        assert digest(changed) == probe[recorded]
        replace_member(source, changed, replacement)
        replacements[source] = replacement

    linked = set()
    argv = command(args.build, args.target)
    for index, token in enumerate(argv):
        if token.endswith(".a") and (source := (args.build / token).resolve()) in replacements:
            linked.add(source)
            argv[index] = str(replacements[source])
        elif token.startswith("-Wl,--dependency-file="):
            argv[index] = f"-Wl,--dependency-file={args.output / 'xllm.link.d'}"
        elif token.startswith(("-Wl,-rpath,", "-Wl,-rpath=")):
            argv[index] = token.replace(r"\$ORIGIN", "$ORIGIN")
    assert linked == set(replacements)
    engine = args.output / "xllm"
    replace_option(argv, "-o", engine)
    subprocess.run(argv, cwd=args.build, check=True)
    lines = subprocess.check_output(["readelf", "-d", engine], text=True).splitlines()
    rpaths = [line for line in lines if "RPATH" in line or "RUNPATH" in line]
    assert any("$ORIGIN" in line for line in rpaths)
    assert all(r"\$ORIGIN" not in line for line in rpaths)
    print(json.dumps({"engine_sha256": digest(engine),
                      "previous_engine_sha256": scheduler["engine_sha256"],
                      "scheduler_archive_sha256": digest(scheduler_archive),
                      "speculative_archive_sha256": digest(args.output / "libspeculative.a"),
                      "runtime_archive_sha256": digest(args.output / "libruntime.a"),
                      "origin_relative_rpath_verified": True}))


if __name__ == "__main__":
    main()
