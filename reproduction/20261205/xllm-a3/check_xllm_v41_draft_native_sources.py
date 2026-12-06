#!/usr/bin/env python3
"""Syntax-check the V4.1 draft cache port using the pinned xLLM compile commands."""

import argparse
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import shlex
import subprocess


PORT_FILES = (
    "xllm/core/framework/speculative/draft_config.cpp",
    "xllm/core/kv_cache/layout/kv_cache_shape.cpp",
    "xllm/core/kv_cache/layout/kv_cache_estimation.cpp",
    "xllm/core/kv_cache/layout/cache_partition_builder.cpp",
    "xllm/core/kv_cache/storage/deepseek_v4_kv_cache_impl.cpp",
    "xllm/core/distributed_runtime/speculative_engine.cpp",
)
DRAFT_RUNTIME_FILE = "xllm/core/runtime/dflash_worker_impl.cpp"
TRIAL_ADMISSION_FILE = "xllm/core/common/options.cpp"


def syntax_arguments(command, original, replacement, overlay, compatibility):
    argv = shlex.split(command["command"])
    if argv.count(str(original)) != 1 or argv.count("-c") != 1 or argv.count("-o") != 1:
        raise ValueError("Expected a single CMake compilation and a single output object")
    output = argv.index("-o")
    del argv[output:output + 2]
    argv[argv.index("-c")] = "-fsyntax-only"
    argv[argv.index(str(original))] = str(replacement)
    argv[1:1] = [f"-I{overlay / 'xllm'}", f"-I{compatibility}", "-iquote", str(original.parent)]
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "compile_commands", "overlay", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--source-file", action="append",
        choices=(*PORT_FILES, DRAFT_RUNTIME_FILE, TRIAL_ADMISSION_FILE),
    )
    args = parser.parse_args()
    source, overlay, output = (path.resolve(strict=True) for path in (args.source, args.overlay, args.output))
    # Recreate the wheel header alias that xLLM's SDK build setup provides.
    compatibility = output / "sdk-headers"
    alias = compatibility / "torch_npu/torch_npu.h"
    alias.parent.mkdir(parents=True)
    shipped_header = Path(find_spec("torch_npu").origin).parent / "include/torch_npu/csrc/libs/torch_npu.h"
    alias.symlink_to(shipped_header.resolve(strict=True))
    commands = json.loads(args.compile_commands.read_bytes())
    checks = []
    for name in args.source_file or PORT_FILES:
        original = source / name
        replacement = overlay / name
        entry, = (command for command in commands if Path(command["file"]) == original)
        argv = syntax_arguments(entry, original, replacement, overlay, compatibility)
        log = output / (replacement.stem + ".syntax.log")
        with log.open("wb") as stream:
            check = subprocess.run(argv, cwd=entry["directory"], stdout=stream, stderr=subprocess.STDOUT)
        checks.append({
            "file": name,
            "source_sha256": hashlib.sha256(replacement.read_bytes()).hexdigest(),
            "syntax_exit": check.returncode,
            "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        })
        print(f"{name} {check.returncode}", flush=True)
    (output / "native-syntax.json").write_text(json.dumps({
        "scope": "Arm64 CANN 9.3 compiler syntax checks with the frozen xLLM include and macro flags",
        "compile_database_sha256": hashlib.sha256(args.compile_commands.read_bytes()).hexdigest(),
        "checks": checks,
        "linked_or_executed": False,
    }, indent=2) + "\n")
    if any(item["syntax_exit"] for item in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
