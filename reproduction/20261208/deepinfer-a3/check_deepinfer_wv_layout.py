"""Check that the host-staged A3 Wv layout preserves the original BF16 weights."""

import argparse
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import torch


def load_method(path):
    classes = ast.parse(path.read_bytes()).body
    cls = next(item for item in classes if isinstance(item, ast.ClassDef) and item.name == 'V4AttentionBase')
    method = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == '_init_wv_o_proj')
    context = {
        'torch': torch,
        'nn': torch.nn,
        'os': os,
        'PLATFORM': SimpleNamespace(is_npu=True),
        'envs': SimpleNamespace(DEEPINFER_ASCEND_DEVICE='910c'),
        'ReplicatedLinear': lambda *_, weight: weight,
        'AttrDict': dict,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), context)
    return context['_init_wv_o_proj']


def check(original, candidate, shape):
    groups, output_width, input_width = shape
    weight = torch.randn(groups * output_width, input_width, dtype=torch.bfloat16)
    out_proj = object()
    cfg = SimpleNamespace(hidden_size=128)
    outputs = []
    for method in (original, candidate):
        layer = SimpleNamespace(n_wv_group=groups, wv_group_dim=input_width)
        source = SimpleNamespace(Wv=SimpleNamespace(weight=weight), o_head_dim=output_width,
                                 out_proj=SimpleNamespace(weight=out_proj))
        method(layer, source, cfg)
        assert source.Wv.weight is None and layer.out_proj is out_proj
        assert layer.wv_weight.shape == (groups, input_width, output_width)
        assert layer.wv_weight.is_contiguous() and not layer.wv_weight.requires_grad
        outputs.append(layer.wv_weight)
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    os.environ['DEEPINFER_910C_CPU_WV_LAYOUT'] = '1'
    original, candidate = map(load_method, (args.original, args.candidate))
    for shape in [(2, 64, 128), (4, 256, 4096), (8, 1024, 4096)]:
        check(original, candidate, shape)
    print('Three BF16 Wv layout cases match exactly on CPU.')


if __name__ == '__main__':
    main()
