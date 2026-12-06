#!/usr/bin/env python3
"""Check whether importing TileLang changes CANN's first INT8 NZ format cast."""

import argparse
from importlib import metadata
import json
import os
import sys

import torch
import torch_npu


def format_cast(label):
    host = torch.arange(32 * 32, dtype=torch.int32).remainder(117).to(torch.int8).reshape(32, 32)
    device = host.to("npu:0")
    transposed = device.transpose(0, 1).contiguous()
    converted = torch_npu.npu_format_cast(transposed, 29)
    torch.npu.synchronize()
    if not torch.equal(converted.cpu(), host.transpose(0, 1)):
        raise ValueError("INT8 NZ format cast changed the logical values")
    print(json.dumps({
        "step": label,
        "equal": True,
        "format": int(torch_npu.get_npu_format(converted)),
        "tvm_modules": sorted(name for name in sys.modules if name in ("tvm", "tilelang", "tvm_ffi")),
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("cann_only", "tilelang_first", "cann_first"))
    args = parser.parse_args()
    torch.npu.set_device(0)
    count = torch.npu.device_count()
    if os.environ.get("ASCEND_VISIBLE_DEVICES") and count != 1:
        raise ValueError("The scope of the Ascend runtime device probe must be one visible device")
    print(json.dumps({
        "case": args.case,
        "device": torch.npu.get_device_name(0),
        "visible_devices": count,
        "acl_op_init_mode": os.environ.get("ACL_OP_INIT_MODE"),
        "torch_npu": metadata.version("torch-npu"),
    }), flush=True)
    if args.case != "tilelang_first":
        format_cast("before_tilelang")
    if args.case != "cann_only":
        import tilelang

        print(json.dumps({"step": "tilelang_import", "version": tilelang.__version__}), flush=True)
        format_cast("after_tilelang")


if __name__ == "__main__":
    main()
