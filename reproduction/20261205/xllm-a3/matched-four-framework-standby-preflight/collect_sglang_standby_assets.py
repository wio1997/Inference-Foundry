"""List the static files needed by a measured SGLang runtime's Docker argv."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys


NATIVE_FILES = {
    "SGLANG_DSV41_FUSED_MOE_OPAPI",
    "SGLANG_DSV41_FUSED_MOE_LIBRARY",
    "SGLANG_V41_A3_OPAPI_LIBRARY",
    "SGLANG_V41_A3_ROUTER_EXTENSION",
    "SGLANG_V41_CANDIDATE_EXTENSION",
    "SGLANG_V41_ROPE_CORE5_EXTENSION",
}
VENDOR_ROOT = "SGLANG_V41_CANDIDATE_VENDOR_ROOT"


def native_files_for(runtime, args):
    files = set()
    for flag, assignment in zip(args, args[1:]):
        if flag != "-e":
            continue
        name, _, value = assignment.partition("=")
        if name not in NATIVE_FILES and name != VENDOR_ROOT:
            continue
        path = Path(value)
        if not path.is_relative_to("/task"):
            continue
        relative = path.relative_to("/task")
        if not relative.parts or ".." in relative.parts:
            raise ValueError(f"Invalid task mount path for {name}")
        source = runtime / relative
        if name in NATIVE_FILES:
            if not source.is_file():
                raise FileNotFoundError(relative)
            files.add(relative)
        if name in {VENDOR_ROOT, "SGLANG_DSV41_FUSED_MOE_OPAPI"}:
            vendor = source if name == VENDOR_ROOT else source.parents[2]
            if not vendor.is_dir():
                raise FileNotFoundError(vendor.relative_to(runtime))
            files.update(path.relative_to(runtime) for path in vendor.rglob("*") if path.is_file())
    return files


def files_for(runtime, launch):
    plan = json.loads((runtime / "asset-plan.json").read_bytes())
    files = {Path(name) for name in plan["files"]}
    files.update(map(Path, ("asset-plan.json", "assets-state.json", "datasets/manifest.json")))
    if (runtime / "fusion-source-receipt.json").is_file():
        files.add(Path("fusion-source-receipt.json"))
    args = shlex.split(launch.read_text())
    files.update(native_files_for(runtime, args))
    for i, value in enumerate(args):
        if i == 0 or args[i - 1] != "-v":
            continue
        source = Path(value.split(":", 1)[0])
        if source == runtime or runtime not in source.parents:
            continue
        files.add(source.relative_to(runtime))
        if source.is_dir():
            files.update(path.relative_to(runtime) for path in source.rglob("*"))
    for relative in files:
        assert not relative.is_absolute() and ".." not in relative.parts
        assert relative.parts[0] not in {"baseline", "results", "client-tmp"}, relative
        assert relative.suffix not in {".jsonl", ".log", ".sqlite"}, relative
        assert (runtime / relative).exists(), relative
    return sorted(files, key=os.fsencode)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("launch", type=Path)
    args = cli.parse_args()
    for path in files_for(args.runtime.resolve(strict=True), args.launch.resolve(strict=True)):
        sys.stdout.buffer.write(os.fsencode(path) + b"\0")


if __name__ == "__main__":
    main()
