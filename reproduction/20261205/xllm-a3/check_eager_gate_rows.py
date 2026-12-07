"""Compare the fixed and chunked Engram gate using the image's CPU Torch."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def extract(path: Path):
    tree = ast.parse(path.read_text())
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Engram')
    names = {'forward', '_apply_gate'}
    methods = [node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name in names]
    environment = {'torch': torch, 'in_acl_graph': lambda: False, '_ENGRAM_GATE_CLAMP': 1e-6}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), environment)
    return environment


class Projection:
    weight = SimpleNamespace(dtype=torch.bfloat16)

    def __call__(self, rows):
        return rows


def check_cases(original, candidate, *, shape, gate_rows, rotate):
    token_count, heads, dim = shape
    query_scale, key_scale = (torch.rand(heads, dim).to(torch.bfloat16) for _ in range(2))
    hidden = torch.randn(token_count, heads, dim).to(torch.bfloat16)
    rows = torch.randn(token_count, 1, (heads + 1) * dim).to(torch.bfloat16)
    module = SimpleNamespace(wkv=Projection(), q_weight=query_scale, k_weight=key_scale,
                             eps=1e-6, gate_unrotate=rotate, embed=lambda _: rows)
    module._apply_gate = candidate['_apply_gate'].__get__(module)
    checked = 0
    for mask in (None, (torch.arange(token_count) % 3 != 0).view(1, -1)):
        expected = original['forward'](module, hidden, None, mask)
        for chunk in gate_rows:
            module.eager_gate_rows = chunk
            output = candidate['forward'](module, hidden, None, mask, prefetched=rows)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    original, candidate = extract(args.original), extract(args.candidate)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rotation = torch.eye(16).roll(1, dims=1)
    tested = 0
    for token_count in (7, 16, 65):
        for matrix in (None, rotation):
            tested += check_cases(original, candidate, shape=(token_count, 4, 64),
                                  gate_rows=(0, 1, 8, 16, 64), rotate=matrix)
    for token_count in (512, 513, 1025):
        tested += check_cases(original, candidate, shape=(token_count, 4, 5120),
                              gate_rows=(512,), rotate=None)
    print(f'CPU Torch {torch.__version__}: {tested} bitwise-matched cases')


if __name__ == '__main__':
    main()
