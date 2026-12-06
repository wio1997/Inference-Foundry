"""List the static files needed by a measured SGLang runtime's Docker argv."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys


def files_for(runtime, launch):
    plan = json.loads((runtime / "asset-plan.json").read_bytes())
    files = {Path(name) for name in plan["files"]}
    files.update(map(Path, ("asset-plan.json", "assets-state.json", "datasets/manifest.json")))
    if (runtime / "fusion-source-receipt.json").is_file():
        files.add(Path("fusion-source-receipt.json"))
    args = shlex.split(launch.read_text())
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
