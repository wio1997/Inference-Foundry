#!/usr/bin/env python3
"""Identify the first actual TileLang import in the native xLLM initializer."""

from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
import json
import os
from pathlib import Path
import sys
import traceback

import torch
import torch_npu


class TileLangImportObserved(RuntimeError):
    def __init__(self, frames):
        self.frames = frames


class TraceTileLangLoader(SourceFileLoader):
    def exec_module(self, module):
        frames = [
            {"path": "/".join(Path(frame.filename).parts[-5:]),
             "line": frame.lineno, "function": frame.name}
            for frame in traceback.extract_stack()
            if not frame.filename.startswith("<")
        ]
        raise TileLangImportObserved(frames)


class TraceTileLangFinder(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "tilelang":
            return None
        spec = PathFinder.find_spec(name, path)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            spec.loader = TraceTileLangLoader(name, spec.origin)
        return spec


def main():
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise ValueError("The startup probe requires one visible NPU")
    sys.meta_path.insert(0, TraceTileLangFinder())
    optional_disabled = os.environ.get("XLLM_PREPARE_OPTIONAL_TILELANG") == "0"
    try:
        from xllm import xllm_export  # noqa: F401 - registers the native torch operations
        from xllm.python import initialize_runtime

        initialize_runtime()
    except TileLangImportObserved as observation:
        print(json.dumps({
            "scope": "Intercepted the first Python TileLang import before executing its module",
            "device": torch_npu.npu.get_device_name(0),
            "stack": observation.frames,
        }, indent=2))
        if optional_disabled:
            raise RuntimeError("The adapted initializer still tries to import TileLang") from observation
    else:
        if not optional_disabled:
            raise RuntimeError("The default initializer completed without importing TileLang")
        from probe_xllm_cann_tilelang_order import format_cast
        from xllm_kernel import runtime

        prepared = runtime._prepared
        omitted = ("shared_full_indices_out", "sfa_dcp_remap_out", "split_qkv_rmsnorm_mrope", "causal_conv1d_decode")
        if any(name in prepared for name in omitted):
            raise ValueError("A TileLang-exclusive adapter was prepared")
        needed = ("sparse_attn_sharedkv", "quant_lightning_indexer", "hc_pre", "moe_gating_top_k")
        selected = {name: prepared[name].spec.name for name in needed}
        format_cast("after_xllm_native_initialization")
        print(json.dumps({
            "scope": "The native initializer and one CANN format cast completed without importing TileLang",
            "optional_omissions": omitted,
            "required_v41_bindings": selected,
            "tilelang_imported": "tilelang" in sys.modules,
        }, indent=2))


if __name__ == "__main__":
    main()
