"""Verify that tiling xLLM's replay-only HC sends the same inputs to the KV writer."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def extract_method(path, class_name, method_name):
    tree = ast.parse(path.read_bytes())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    scope = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
    return scope[method_name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)

    original = extract_method(args.original, 'DeepseekV41DecoderLayer', 'prepare_decoder_replay_kv')
    candidate = extract_method(args.candidate, 'DeepseekV41DecoderLayer', 'prepare_decoder_replay_kv')
    hc_pre = extract_method(args.original, 'DeepseekV41HyperConnection', 'hc_pre')
    cases = [(0, 64, 16), (17, 64, 16), (63, 64, 16), (2048, 5120, 2048),
             (2049, 5120, 2048), (4097, 5120, 2048)]
    for tokens, width, rows in cases:
        hidden = torch.randn(tokens, 4, width, dtype=torch.bfloat16)
        mix = torch.randn(tokens, 4)
        positions, cos_sin = torch.arange(tokens), torch.ones(1, 2)
        recorded = []
        layer = SimpleNamespace(
            replay_hc_rows=rows,
            hc=SimpleNamespace(hc_pre=lambda x, mix: hc_pre(None, x, mix)),
            input_layernorm=torch.nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16),
            self_attn=SimpleNamespace(prepare_decoder_replay_kv=lambda *args: recorded.append(args)),
        )
        with torch.inference_mode():
            original(layer, hidden, mix, positions, cos_sin)
            candidate(layer, hidden, mix, positions, cos_sin)
        expected, observed = recorded
        torch.testing.assert_close(expected[0], observed[0], rtol=0, atol=0)
        assert expected[1] is observed[1] is positions
        assert expected[2] is observed[2] is cos_sin
    print(f'CPU Torch {torch.__version__}: {len(cases)} replay HC cases matched exactly')


if __name__ == '__main__':
    main()
