#!/usr/bin/env python3
"""Test private TileLang TVM ELF names after loading the CANN TVM library."""

import argparse
import ctypes
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess


def run_command(*command):
    return subprocess.check_output(command, text=True).strip()


def relocate(tilelang_lib_dir, staging_dir):
    module = staging_dir / "libtilelang_module.so"
    shutil.copyfile(tilelang_lib_dir / module.name, module)
    renamed = {}
    for original in ("libtvm.so", "libtvm_runtime.so"):
        distinct_name = "libxllm_tilelang_" + original.removeprefix("lib")
        distinct = staging_dir / distinct_name
        shutil.copyfile(tilelang_lib_dir / original, distinct)
        run_command("patchelf", "--set-soname", distinct_name, str(distinct))
        renamed[original] = distinct_name
    for path in [module, *(staging_dir / name for name in renamed.values())]:
        needed = run_command("patchelf", "--print-needed", str(path)).splitlines()
        for old, new in renamed.items():
            if old in needed:
                run_command("patchelf", "--replace-needed", old, new, str(path))
        run_command("patchelf", "--add-rpath", "$ORIGIN", str(path))
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("original", "distinct", "distinct_deepbind"))
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--cann-tvm", type=Path, required=True)
    args = parser.parse_args()
    tilelang = find_spec("tilelang")
    tilelang_lib_dir = Path(tilelang.origin).parent / "lib"
    module = tilelang_lib_dir / "libtilelang_module.so"
    mode = os.RTLD_NOW | os.RTLD_LOCAL
    if args.variant != "original":
        module = relocate(tilelang_lib_dir, args.scratch)
    if args.variant == "distinct_deepbind":
        mode |= os.RTLD_DEEPBIND
    ctypes.CDLL(str(args.cann_tvm), mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    try:
        ctypes.CDLL(str(module), mode=mode)
    except OSError as failure:
        print(json.dumps({"variant": args.variant, "loaded": False, "error": failure.args[0]}))
        raise SystemExit(1) from failure
    print(json.dumps({
        "variant": args.variant, "loaded": True,
        "tvm_needed": [name for name in run_command("patchelf", "--print-needed", str(module)).splitlines()
                       if "tvm" in name],
        "scope": "Native ELF loading only, without Python TVM registration or a device operator",
    }))


if __name__ == "__main__":
    main()
