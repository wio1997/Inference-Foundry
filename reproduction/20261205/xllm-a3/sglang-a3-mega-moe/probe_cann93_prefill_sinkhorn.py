import ast
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch_npu  # Registers the NPU backend.
import triton
import triton.language as tl

from sglang_cann93_prefill_sinkhorn import split


def reference(mixes, scale, base, eps):
    pre, post, comb = [(chunk * scale[index] + shift) for index, (chunk, shift) in
                       enumerate(zip(mixes.split((4, 4, 16), -1), base.split((4, 4, 16)), strict=True))]
    comb = comb.unflatten(-1, (4, 4)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.sigmoid() + eps, 2 * post.sigmoid(), comb


def main():
    source = Path(sys.argv[1])
    names = {"_hc_split_sinkhorn_triton_kernel", "_hc_split_sinkhorn_triton", "hc_split_sinkhorn"}
    parsed = ast.parse(source.read_text())
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    namespace = dict(torch=torch, triton=triton, tl=tl, __name__=__name__)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    fallback = namespace["hc_split_sinkhorn"]
    generator = torch.Generator().manual_seed(18)
    device = torch.device("npu:0")
    outputs = []
    for rows in (2048, 4096):
        mixes = torch.randn((rows, 1, 24), generator=generator)
        scale = torch.tensor([0.5, 0.75, 1.25])
        base = torch.randn(24, generator=generator)
        expected = reference(mixes, scale, base, 1e-6)
        actual = split(mixes.to(device), scale.to(device), base.to(device), residual=None, fallback=fallback)
        errors = []
        for got, want in zip(actual, expected, strict=True):
            got = got.cpu()
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
            errors.append((got - want).abs().max().item())
        outputs.append({"rows": rows, "max_absolute_error_pre_post_comb": errors})
    print(json.dumps({"sinkhorn_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "atol_rtol": [2e-5, 2e-5], "cases": outputs}, indent=2))


if __name__ == "__main__":
    main()
