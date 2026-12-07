#!/usr/bin/env python3
"""Run a CANN format cast and a TileLang vector kernel in one Ascend process."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

from prepare_xllm_tilelang_isolation import PRIVATE_TVM, activate
from probe_xllm_cann_tilelang_order import format_cast


def tilelang_add(tilelang):
    import tilelang.language as T

    @tilelang.jit(
        out_idx=[2],
        target="ascendc",
        pass_configs={"tl.ascend_auto_sync": True, "tl.ascend_memory_planning": True},
    )
    def compile_add():
        @T.prim_func
        def add_kernel(
            left: T.Tensor((2, 128), "float32"),
            right: T.Tensor((2, 128), "float32"),
            output: T.Tensor((2, 128), "float32"),
        ):
            with T.Kernel(1, is_npu=True) as (core, vector), T.Scope("V"):
                x = T.alloc_ub((128,), "float32")
                y = T.alloc_ub((128,), "float32")
                z = T.alloc_ub((128,), "float32")
                T.copy(left[vector, :], x)
                T.copy(right[vector, :], y)
                T.tile.add(z, x, y)
                T.copy(z, output[vector, :])

        return add_kernel

    lhs = torch.arange(256, dtype=torch.float32).reshape(2, 128)
    rhs = torch.full_like(lhs, 11)
    operator = compile_add()
    output = operator(lhs.to("npu:0"), rhs.to("npu:0"))
    torch.npu.synchronize()
    if not torch.equal(output.cpu(), lhs + rhs):
        raise ValueError("TileLang vector addition differs from the CPU reference")
    print(json.dumps({"step": "tilelang_vector_add", "equal": True, "elements": lhs.numel()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", choices=("cann_first", "tilelang_first"))
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise ValueError("The device probe requires one visible NPU")
    print(json.dumps({
        "order": args.order,
        "device": torch.npu.get_device_name(0),
        "preload_active": bool(os.environ.get("LD_PRELOAD")),
    }), flush=True)
    if args.order == "cann_first":
        format_cast("before_tilelang_activation")
    tilelang = activate(args.workspace)
    if tilelang.tvm.__name__ != PRIVATE_TVM:
        raise ValueError("TileLang did not import its private TVM")
    format_cast("before_tilelang_vector_add")
    tilelang_add(tilelang)
    format_cast("after_tilelang_vector_add")
    cann_tvm = sys.modules.get("tvm")
    if cann_tvm is tilelang.tvm:
        raise ValueError("CANN and TileLang share the same Python TVM module")
    print(json.dumps({
        "step": "runtime_identity",
        "tilelang_tvm": tilelang.tvm.__name__,
        "cann_tvm": getattr(cann_tvm, "__name__", None),
        "tilelang_version": tilelang.__version__,
    }), flush=True)


if __name__ == "__main__":
    main()
