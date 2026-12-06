"""Compile one xLLM scheduler object and link an isolated A3 engine."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/continuous_scheduler.cpp.o")
ARCHIVE = Path("xllm/core/scheduler/libscheduler.a")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def command(build, target):
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", str(target)], cwd=build, text=True,
    ).splitlines()
    tokens = shlex.split(lines[-1])
    if tokens[:2] == [":", "&&"] and tokens[-2:] == ["&&", ":"]:
        tokens = tokens[2:-2]
    if any(token in ("&&", "||", "|", ";", ">", "<") or token.startswith("@") for token in tokens):
        raise ValueError(f"Unsupported cached Ninja command for {target}")
    return tokens


def replace_option(tokens, option, path):
    index, = [index for index, token in enumerate(tokens) if token == option]
    tokens[index + 1] = str(path)


def build_engine(build, target, output):
    archive = (build / ARCHIVE).resolve()
    original_hash = digest(archive)
    local_object = output / OBJECT.name
    local_archive = output / ARCHIVE.name
    compile_args = command(build, OBJECT)
    source, = [Path(x) for x in compile_args if x.endswith("/xllm/core/scheduler/continuous_scheduler.cpp")]
    replace_option(compile_args, "-o", local_object)
    if "-MF" in compile_args:
        replace_option(compile_args, "-MF", output / "continuous_scheduler.cpp.o.d")
    subprocess.run(compile_args, cwd=build, check=True)
    shutil.copyfile(archive, local_archive)
    subprocess.run(["ar", "rcs", local_archive, local_object], check=True)
    members = subprocess.check_output(["ar", "t", local_archive], text=True).splitlines()
    assert members.count(OBJECT.name) == 1

    link_args = command(build, target)
    duplicates = [index for index, token in enumerate(link_args)
                  if token.endswith("/libscheduler.a") and (build / token).resolve() == archive]
    assert duplicates
    for index in duplicates:
        link_args[index] = str(local_archive)
    link_args = [
        f"-Wl,--dependency-file={output / 'xllm.link.d'}"
        if token.startswith("-Wl,--dependency-file=")
        else token
        for token in link_args
    ]
    link_args = [
        token.replace(r"\$ORIGIN", "$ORIGIN")
        if token.startswith(("-Wl,-rpath,", "-Wl,-rpath="))
        else token
        for token in link_args
    ]
    engine = output / "xllm"
    replace_option(link_args, "-o", engine)
    subprocess.run(link_args, cwd=build, check=True)
    with engine.open("rb") as handle:
        assert handle.read(4) == b"\x7fELF"
    dynamic = subprocess.check_output(["readelf", "-d", engine], text=True)
    rpaths = [line for line in dynamic.splitlines() if "RPATH" in line or "RUNPATH" in line]
    assert rpaths and any("$ORIGIN" in line for line in rpaths)
    assert all(r"\$ORIGIN" not in line for line in rpaths)
    assert digest(archive) == original_hash
    return {"compiled_source_sha256": digest(source), "scheduler_object_sha256": digest(local_object),
            "scheduler_archive_sha256": digest(local_archive), "engine_sha256": digest(engine),
            "scheduler_archive_link_references": len(duplicates), "origin_relative_rpath_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_engine(args.build, args.target, args.output)))


if __name__ == "__main__":
    main()
