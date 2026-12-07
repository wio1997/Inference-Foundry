"""Compare the original and tiled V4.1 FP4 arithmetic in Torch."""

import argparse
import ast
from pathlib import Path

import torch


def load_function(path):
    functions = {'fp4_act_qdq_e8m0', '_fp4_act_qdq_e8m0_tile', '_pow2', '_log2_ceil', '_round_e2m1', '_e2m1_tables'}
    tables = {'_FP4_E2M1_MAX', '_FP4_E8M0_AMAX_FLOOR', '_E2M1_POSITIVE_VALUES', '_E2M1_MIDPOINTS',
              '_E2M1_MIDPOINT_EVEN_INDEX', '_E2M1_TABLE_CACHE'}
    module = ast.parse(path.read_bytes())
    selected = []
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id in tables for x in node.targets):
            selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in tables:
            selected.append(node)
    scope = {'torch': torch}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope['fp4_act_qdq_e8m0']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('tiled', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    original, tiled = load_function(args.original), load_function(args.tiled)
    rng = torch.Generator().manual_seed(57041)
    for shape, dtype, noncontiguous in (
        ((49, 32, 128), torch.bfloat16, False),
        ((513, 32, 128), torch.bfloat16, False),
        ((513, 128, 32), torch.float32, True),
        ((8193, 128), torch.bfloat16, False),
    ):
        x = torch.randn(shape, generator=rng).to(dtype)
        if noncontiguous:
            x = x.transpose(1, 2)
        x.reshape(-1, x.shape[-1])[0, :8] = torch.tensor([0, 0.25, -0.75, 1.25, 1.75, -2.5, 3.5, 6.0], dtype=dtype)
        expected, actual = original(x), tiled(x)
        assert actual.is_contiguous() and actual.dtype == expected.dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(tuple(x.shape), str(dtype), 'noncontiguous' if noncontiguous else 'contiguous', 'bitwise equal')
