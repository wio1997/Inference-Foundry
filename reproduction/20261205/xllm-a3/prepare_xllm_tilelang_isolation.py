#!/usr/bin/env python3
"""Prepare and import a private TileLang/TVM copy without claiming Python's tvm name."""

import argparse
import builtins
import ctypes
import hashlib
import importlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import find_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from probe_xllm_tilelang_tvm_linkage import relocate


PRIVATE_TVM = "_xllm_tilelang_tvm"
TVM_SUBDIR = Path("3rdparty/tvm/python/tvm")


def replace_once(path, original, replacement):
    text = path.read_text()
    if text.count(original) != 1:
        raise ValueError(f"Unexpected installed TileLang layout at {path.name}")
    path.write_text(text.replace(original, replacement))


def prepare_cython_adapter(tilelang_root):
    directory = tilelang_root / "jit/adapter/cython"
    source = directory / "cython_wrapper.pyx"
    for suffix in (" import tir", ".tir import stmt_functor", ".arith import Analyzer"):
        replace_once(source, "from tvm" + suffix, "from " + PRIVATE_TVM + suffix)
    cache = directory / ".cycache" / f"py{sys.version_info.major}{sys.version_info.minor}"
    cache.mkdir(parents=True, exist_ok=True)
    cpp = cache / "cython_wrapper.cpp"
    pending = cache / "cython_wrapper.so.next"
    cython = shutil.which("cython") or shutil.which("cython3")
    compiler = shutil.which("c++")
    if not cython or not compiler:
        raise RuntimeError("Preparing the private TileLang adapter requires Cython and C++")
    subprocess.run([cython, str(source), "--cplus", "-o", str(cpp)], check=True)
    subprocess.run(
        [compiler, "-shared", "-pthread", "-fPIC", "-fwrapv", "-O2",
         "-fno-strict-aliasing", f"-I{sysconfig.get_path('include')}", str(cpp), "-o", str(pending)],
        check=True,
    )
    pending.replace(cache / "cython_wrapper.so")
    (cache / "md5.txt").write_text(hashlib.sha256(source.read_bytes()).hexdigest())


def prepare(destination, deep_bind=False):
    destination.mkdir()
    source = Path(find_spec("tilelang").origin).parent
    copy = destination / "tilelang"
    shutil.copytree(source, copy, symlinks=True)
    library_dir = copy / "lib"
    with tempfile.TemporaryDirectory(prefix="relocated-", dir=destination) as work:
        relocated = Path(work)
        relocate(source / "lib", relocated)
        for library in relocated.iterdir():
            library.replace(library_dir / library.name)
    tvm = copy / TVM_SUBDIR
    base = tvm / "_ffi/base.py"
    replace_once(base, "    lib_path = libinfo.find_lib_path()",
                 '    from pathlib import Path\n'
                 '    lib_path = [str(Path(__file__).resolve().parents[5] / "lib" / "libxllm_tilelang_tvm.so")]')
    local_mode = "ctypes.RTLD_LOCAL | os.RTLD_DEEPBIND" if deep_bind else "ctypes.RTLD_LOCAL"
    replace_once(base, "ctypes.CDLL(lib_path[0], ctypes.RTLD_GLOBAL)",
                 f"ctypes.CDLL(lib_path[0], {local_mode})")
    replace_once(base, '_FFI_MODE = os.environ.get("TVM_FFI", "auto")', '_FFI_MODE = "ctypes"')
    if deep_bind:
        replace_once(copy / "__init__.py", "ctypes.CDLL(lib_path[0])", f"ctypes.CDLL(lib_path[0], {local_mode})")
    registry = tvm / "_ffi/registry.py"
    replace_once(
        registry, "    module = sys.modules[module_name]",
        '    if module_name == "tvm" or module_name.startswith("tvm."):\n'
        '        module_name = __package__.split(".", 1)[0] + module_name[3:]\n'
        '    module = sys.modules[module_name]',
    )
    (destination / "empty-python-path").mkdir()
    prepare_cython_adapter(copy)


def import_private_tvm(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == "tvm" or name.startswith("tvm.")):
        name = PRIVATE_TVM + name[3:]
    return builtins.__import__(name, globals, locals, fromlist, level)


class TileLangScopeLoader(SourceFileLoader):
    def exec_module(self, module):
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_private_tvm}
        super().exec_module(module)


class TileLangScopeFinder(MetaPathFinder):
    def __init__(self, workspace):
        self.tilelang_root = workspace / "tilelang"
        self.tvm_root = self.tilelang_root / TVM_SUBDIR

    def find_spec(self, fullname, path=None, target=None):
        package = fullname.split(".", 1)[0]
        if package not in ("tilelang", PRIVATE_TVM):
            return None
        if fullname == package:
            root = self.tilelang_root if package == "tilelang" else self.tvm_root
            init = str(root / "__init__.py")
            return spec_from_file_location(
                fullname, init, loader=TileLangScopeLoader(fullname, init),
                submodule_search_locations=[str(root)],
            )
        spec = PathFinder.find_spec(fullname, path)
        if spec and isinstance(spec.loader, SourceFileLoader):
            spec.loader = TileLangScopeLoader(fullname, spec.origin)
        return spec


def activate(workspace):
    already_loaded = sys.modules.get("tilelang")
    if already_loaded is not None:
        raise RuntimeError("Install the task's TileLang isolation before importing TileLang")
    finder = TileLangScopeFinder(workspace)
    original_tvm = sys.modules.get("tvm")
    sys.meta_path.insert(0, finder)
    original_path = sys.path[:]
    keys = ("PYTHONPATH", "TVM_IMPORT_PYTHON_PATH", "TVM_LIBRARY_PATH")
    previous_environment = {key: os.environ.get(key) for key in keys}
    os.environ["TVM_IMPORT_PYTHON_PATH"] = str(workspace / "empty-python-path")
    try:
        tilelang = importlib.import_module("tilelang")
        if tilelang.tvm.__name__ != PRIVATE_TVM or sys.modules.get("tvm") is not original_tvm:
            raise RuntimeError("TileLang imported through the CANN Python namespace")
        return tilelang
    except BaseException:
        sys.meta_path.remove(finder)
        raise
    finally:
        sys.path[:] = original_path
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check-import"))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--cann-tvm", type=Path)
    parser.add_argument("--deep-bind", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workspace, args.deep_bind)
    else:
        if args.cann_tvm:
            ctypes.CDLL(str(args.cann_tvm), mode=os.RTLD_NOW | os.RTLD_GLOBAL)
        tilelang = activate(args.workspace)
        print(json.dumps({
            "tilelang_version": tilelang.__version__,
            "tilelang_tvm_namespace": tilelang.tvm.__name__,
            "canonical_tvm_imported_by_tilelang": "tvm" in sys.modules,
            "cann_tvm_preloaded": args.cann_tvm is not None,
            "registered_tilelang_pass_configs": hasattr(tilelang, "PassConfigKey"),
        }, indent=2))


if __name__ == "__main__":
    main()
