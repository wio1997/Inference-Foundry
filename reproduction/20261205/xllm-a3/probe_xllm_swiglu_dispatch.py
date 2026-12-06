"""Validate the installed candidate guard and its quantized consumer."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    spec = importlib.util.spec_from_file_location("reference", root / "probe_xllm_v41_shared_swiglu_tiles.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    old = ref.load(root / "original.py")
    candidate = ref.load(root / "native-candidate/xllm/python/models/deepseek_v32.py")
    torch.npu.set_device(0)
    torch.npu.manual_seed(42)
    torch.set_num_threads(2)
    inner = torch_npu.npu_clipped_swiglu
    calls = []
    def spy(x, **kwargs):
        calls.append([list(x.shape), str(x.dtype), kwargs])
        return inner(x, **kwargs)
    torch_npu.npu_clipped_swiglu = spy
    reports = []
    for rows, width, strided, limit, use_native in (
        (5, 4608, False, 10.0, False),
        (513, 4608, True, 10.0, False),
        (513, 4608, False, 7.5, False),
        (513, 4608, False, 10.0, True),
        (8192, 4608, False, 10.0, True),
        (32768, 4608, False, 10.0, True),
    ):
        shape = (width, rows) if strided else (rows, width)
        x = torch.randn(shape, device="npu:0", dtype=torch.bfloat16).mul_(9)
        if strided:
            x = x.transpose(0, 1)
        before = len(calls)
        a, b = old(x, limit), candidate(x, limit)
        assert len(calls) == before + int(use_native)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        qa, sa = torch_npu.npu_dynamic_quant(a)
        qb, sb = torch_npu.npu_dynamic_quant(b)
        torch.testing.assert_close(qa, qb, rtol=0, atol=0)
        torch.testing.assert_close(sa, sb, rtol=0, atol=0)
        reports.append({"rows": rows, "width": width, "strided": strided, "limit": limit, "native_called": use_native,
                        "numeric_equal": True, "dynamic_quant_int8_and_scale_equal": True})
    print(json.dumps({"dispatch_validated": True, "cases": reports}))


if __name__ == "__main__":
    main()
