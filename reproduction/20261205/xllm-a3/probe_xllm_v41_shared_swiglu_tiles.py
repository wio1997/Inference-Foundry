"""Compare the original and tiled shared-expert SwiGLU clamp."""

import argparse
import ast
import json
from pathlib import Path

import torch


def load(path):
    tree = ast.parse(path.read_bytes())
    names = {"_swiglu_with_clamp", "_swiglu_clamp_float"}
    methods = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    return scope["_swiglu_with_clamp"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--npu", action="store_true")
    args = p.parse_args()
    if args.npu:
        import torch_npu

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    device = "npu:0" if args.npu else "cpu"
    torch.set_num_threads(2)
    before, after = load(args.before), load(args.after)
    gen = torch.Generator().manual_seed(491)
    checks = []
    cases = [
        ((5, 4608), torch.bfloat16, False, 10.0),
        ((513, 4608), torch.bfloat16, False, 10.0),
        ((773, 4608), torch.bfloat16, True, 7.5),
        ((1027, 2048), torch.float32, False, 10.0),
    ]
    for (rows, width), dtype, strided, limit in cases:
        shape = (width, rows) if strided else (rows, width)
        x = (torch.randn(shape, generator=gen) * 9).to(dtype=dtype, device=device)
        if strided:
            x = x.transpose(0, 1)
        old, new = before(x, limit).cpu(), after(x, limit).cpu()
        torch.testing.assert_close(new, old, rtol=0, atol=0)
        checks.append({"shape": list(x.shape), "dtype": str(dtype), "strided": strided, "bitwise_equal": True})
    print(json.dumps({"device": device, "checks": checks}))


if __name__ == "__main__":
    main()
