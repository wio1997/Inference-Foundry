#!/usr/bin/env python3
"""Check the actual Engram verifier methods using CPU tensors and fixed history."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
from torch import nn


def build_fixture(path):
    tree = ast.parse(path.read_bytes())
    hasher, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EngramHasher")
    compute, = (node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "compute_engram_hash_ids")
    methods = [node for node in hasher.body if getattr(node, "name", "") in ("forward", "_torch_hash_ids", "hash_windows")]
    cls = ast.ClassDef(name="EngramHasher", bases=hasher.bases, keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[compute, cls], type_ignores=[]))
    bindings = {
        "torch": torch, "nn": nn, "ForwardBatch": object, "Optional": Optional,
        "MODE_DECODE": 0, "MODE_VERIFY": 1, "MODE_EXTEND": 2, "_cuda_kernels": lambda _: False,
    }
    exec(compile(module, str(path), "exec"), bindings)
    module = bindings["EngramHasher"]()
    module.history = torch.tensor([[5, 7], [11, 17], [19, 23], [29, 31]], dtype=torch.int32)
    module.max_ngram_size = 3
    module.token_map = torch.arange(128, dtype=torch.int64)
    module.multipliers = torch.tensor([[11, 13, 19], [23, 31, 37]])
    module.primes = torch.tensor([[[37], [43]], [[47], [53]]])
    module.offsets = torch.tensor([[0, 37], [0, 47]])
    module.image_token_id = None
    module.pad_id = 0
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("patched", type=Path)
    args = parser.parse_args()
    original, patched = (build_fixture(path) for path in (args.original, args.patched))
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False, is_extend=lambda: True,
                                     is_target_verify=lambda: True, is_decode=lambda: False),
        req_pool_indices=torch.tensor([0, 1, 2]),
        ragged_verify_layout=None,
        spec_info=SimpleNamespace(draft_token_num=5),
        dp_spec_prefill_coordination_applied=False,
        global_num_token_non_padded_cpu=15,
    )
    ids = torch.arange(1, 16)
    positions = torch.arange(64, 79)
    batch.positions = positions
    expected = original(ids, batch)
    assert torch.equal(patched(ids, batch), expected)

    def padded(count, value):
        batch.positions = torch.cat((positions, torch.zeros(count, dtype=torch.int64)))
        return torch.cat((ids, torch.full((count,), value, dtype=torch.int64)))

    original_history = patched.history.clone()
    batch.dp_spec_prefill_coordination_applied = True
    for count in (1, 2, 3):
        first = patched(padded(count, 63), batch)
        second = patched(padded(count, 85), batch)
        assert first.shape[0] == 15 + count
        assert torch.equal(first[:15], expected) and torch.equal(first, second)
        assert torch.equal(patched.history, original_history)

    rejected = 0
    for flag, count in ((False, 15), (True, 14), (True, 16)):
        batch.dp_spec_prefill_coordination_applied = flag
        batch.global_num_token_non_padded_cpu = count
        try:
            patched(padded(1, 63), batch)
        except AssertionError:
            rejected += 1
    assert rejected == 3
    print(json.dumps({"valid_tokens": 15, "block_width": 5, "tested_padding_suffixes": [1, 2, 3],
                      "real_hashes_identical": True, "padding_contents_ignored": True,
                      "history_unchanged": True, "invalid_inputs_rejected": rejected}))


if __name__ == "__main__":
    main()
