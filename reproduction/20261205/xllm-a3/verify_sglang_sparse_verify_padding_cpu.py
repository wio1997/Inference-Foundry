#!/usr/bin/env python3
"""Check coordinated target-verify padding against the original sparse helper."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def load_mapper(path):
    module = ast.parse(path.read_bytes())
    function, = (node for node in module.body if isinstance(node, ast.FunctionDef)
                 and node.name == "token_req_indices")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope["token_req_indices"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("patched", type=Path)
    args = parser.parse_args()
    original, patched = (load_mapper(path) for path in (args.original, args.patched))

    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([5, 11, 23], dtype=torch.int32),
        forward_mode=SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True),
        ragged_verify_layout=None,
        spec_info=SimpleNamespace(draft_token_num=5),
        dp_spec_prefill_coordination_applied=True,
        global_num_token_non_padded_cpu=15,
    )
    real = original(batch, num_tokens=15)
    assert torch.equal(real, patched(batch, num_tokens=15))
    assert torch.equal(real, patched(batch, num_tokens=None))
    assert real.tolist() == [5] * 5 + [11] * 5 + [23] * 5
    for count in (1, 2, 3):
        padded = patched(batch, num_tokens=15 + count)
        assert padded.dtype == torch.int64 and padded.numel() == 15 + count
        assert torch.equal(padded[:15], real) and not padded[15:].any()

    failures = 0
    for mapper, coordinated, nonpad, size in (
        (original, True, 15, 16),
        (patched, False, 15, 16),
        (patched, True, 14, 16),
        (patched, True, 15, 14),
    ):
        batch.dp_spec_prefill_coordination_applied = coordinated
        batch.global_num_token_non_padded_cpu = nonpad
        try:
            mapper(batch, num_tokens=size)
        except RuntimeError:
            failures += 1
    assert failures == 4
    print(json.dumps({
        "real_tokens": 15, "verify_block_width": 5, "tested_suffix_lengths": [1, 2, 3],
        "real_request_indices_unchanged": True, "padding_uses_pool_slot_zero": True,
        "old_operator_mismatch_reproduced": True, "other_invalid_shapes_rejected": 3,
    }))


if __name__ == "__main__":
    main()
