"""Compile the changed cache objects with the original xLLM build commands."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


SOURCES = (
    "xllm/core/common/options.cpp",
    "xllm/core/kv_cache/layout/kv_cache_estimation.cpp",
    "xllm/core/kv_cache/storage/deepseek_v4_kv_cache_impl.cpp",
    "xllm/core/runtime/worker_impl.cpp",
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def compile_objects(baseline, build, stage):
    expected = dict(line.split()[::-1] for line in (stage / "original.sha256").read_text().splitlines())
    commands = json.loads((build / "compile_commands.json").read_text())
    output = stage / "objects"
    output.mkdir(exist_ok=False)
    receipt = []
    for name in SOURCES:
        original = baseline / name
        if sha256(original) != expected[name]:
            raise ValueError(f"Compiler source differs from the verified patch preimage: {name}")
        entry, = (entry for entry in commands if entry["file"] == str(original))
        if Path(entry["directory"]) != build:
            raise ValueError(f"Unexpected compile working directory for {name}")
        args = list(entry["arguments"]) if "arguments" in entry else shlex.split(entry["command"])
        patched = stage / "source" / name
        args[args.index(str(original))] = str(patched)
        object_file = output / f"{original.name}.o"
        args[args.index("-o") + 1] = str(object_file)
        if "-MF" in args:
            args[args.index("-MF") + 1] = str(object_file.with_suffix(".o.d"))
        with (output / f"{original.stem}.log").open("w") as log:
            subprocess.run(args, cwd=build, check=True, stdout=log, stderr=subprocess.STDOUT)
        record = {"source": name, "preimage_sha256": expected[name], "source_sha256": sha256(patched),
                  "object_sha256": sha256(object_file), "original_target": entry.get("output")}
        receipt.append(record)
        print(json.dumps(record), flush=True)
    print(json.dumps({"objects": receipt, "device_mapped": False}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "build", "stage"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compile_objects(args.baseline.resolve(strict=True), args.build.resolve(strict=True), args.stage.resolve(strict=True))
