"""Verify real xLLM token-layout methods against a 16-rank CPU fixture."""

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from xllm_fused_ep_layout import fused_scale_bits, prepare_dispatch, restore_dispatch


def extract_layout(path, distributed):
    parsed = ast.parse(path.read_bytes())
    methods, = [node for node in parsed.body
                if isinstance(node, ast.ClassDef) and node.name == "TokenParallelLayout"]
    source = ast.parse("from __future__ import annotations")
    source.body.append(methods)
    scope = dict(dataclass=dataclass, torch=torch, Sequence=Sequence, distributed=distributed)
    exec(compile(ast.fix_missing_locations(source), str(path), "exec"), scope)
    return scope["TokenParallelLayout"]


class Gather:
    def __init__(self):
        self.shards = []

    def tp_all_gather(self, tensor, dimension, size):
        assert dimension == 0 and size == len(self.shards)
        assert any(torch.equal(tensor, shard) for shard in self.shards)
        return torch.cat(self.shards)


def check(layout_class, gather, counts, valid):
    seen = []
    for dp_rank, (rows, live) in enumerate(zip(counts, valid, strict=True)):
        ids = torch.arange(rows, dtype=torch.int32) + dp_rank * 32
        hidden = ids.unsqueeze(1).to(torch.bfloat16)
        active = torch.arange(rows) < live

        def router(x, tokens):
            assert torch.equal(x[:, 0].to(torch.int32), tokens)
            experts = ((tokens + torch.arange(6).unsqueeze(1)).T % 384).contiguous()
            probs = torch.full_like(experts, 1.0 / 6, dtype=torch.float32)
            return probs, experts

        layouts = [layout_class.from_dp(rows, 4, rank, 4, dp_rank, counts) for rank in range(4)]
        payloads = [prepare_dispatch(layout, hidden, ids, active, router) for layout in layouts]
        outputs = [torch.where(row.active[:, None], row.hidden + 1, 0) for row in payloads]
        gather.shards = [out[:layout.shard_tokens] for out, layout in zip(outputs, layouts, strict=True)]
        expected = torch.where(active[:, None], hidden + 1, 0)
        for layout, payload, out in zip(layouts, payloads, outputs, strict=True):
            assert layout.dispatch_tokens == (max(counts) + 3) // 4
            assert payload.ids.shape[0] == payload.active.numel() == layout.dispatch_tokens
            seen.extend(payload.hidden[payload.active, 0].to(torch.int32).tolist())
            assert torch.equal(restore_dispatch(layout, out), expected)
    expected = [rank * 32 + i for rank, live in enumerate(valid) for i in range(live)]
    assert sorted(seen) == expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_parallel_source", type=Path)
    args = cli.parse_args()
    gather = Gather()
    layout = extract_layout(args.model_parallel_source, gather)
    check(layout, gather, (1, 5, 10, 20), (0, 3, 10, 20))
    check(layout, gather, (20, 20, 20, 20), (0, 5, 15, 20))
    check(layout, gather, (5, 5, 5, 5), (0, 0, 0, 0))
    values = torch.tensor((0.0, 0.0009765625, -0.25, 1.0), dtype=torch.bfloat16)
    expected = [0x00000000, 0x3A800000, 0xBE800000, 0x3F800000]
    assert fused_scale_bits(values).tolist() == expected
    print("Three 16-rank ownership cases, restore order and W8A8 scale encoding passed.")
