#!/usr/bin/env python3
"""Check SWA causality for five speculative verification queries in the actual CSA2 backend."""

import json
from types import ModuleType, SimpleNamespace
import sys

import torch
import xllm.python as runtime

# The SWA-only tensor implementation runs entirely on CPU in this fixture.
kernels = ModuleType("xllm.python.kernels")
runtime.kernels = kernels
sys.modules[kernels.__name__] = kernels

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa2_attention import CSA2SharedRuntime, Csa2AttentionBackend


def main():
    backend = Csa2AttentionBackend(
        compress_ratios=[0],
        sliding_window=8,
        n_layers=1,
        num_heads=1,
        index_topk=512,
        index_n_heads=32,
        index_head_dim=2,
        rope_head_dim=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
    )
    layer = SimpleNamespace(layer_id=0, mode=SimpleNamespace(compress_ratio=0))
    slots = torch.full((2, 8, 2), 99.0)
    slots[1, :2] = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    backend.bind_kv_caches([LayerCache(key=None, value=None, swa=slots)])
    q = torch.ones(5, 1, 2, dtype=torch.float32)
    kv = torch.tensor([[3.0, 1.0], [2.0, 4.0], [5.0, 2.0], [4.0, 6.0], [7.0, 3.0]])

    def attention(q_rows, kv_rows, positions, q_lens, kv_lens):
        metadata = backend._builder.build(
            [torch.ones(len(q_lens), 1, dtype=torch.int32)],
            kv_lens, q_lens, positions,
            is_prefill=False, is_chunked_prefill=max(q_lens) > 1,
            max_query_len=max(q_lens),
        )
        return backend._csa2_attention(
            q_rows, kv_rows, layer, metadata, q_lens, metadata.seq_lens, None, CSA2SharedRuntime()
        )

    grouped = attention(q, kv, torch.arange(2, 7), [5], [7])
    expanded = attention(q, kv, torch.arange(2, 7), [1] * 5, list(range(3, 8)))
    sequential = []
    for row in range(5):
        pos = row + 2
        sequential.append(attention(q[row:row+1], kv[row:row+1], torch.tensor([pos]), [1], [pos+1]))
        slots[1, pos].copy_(kv[row])
    sequential = torch.cat(sequential)
    torch.testing.assert_close(grouped, sequential, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(expanded[:1], sequential[:1], rtol=1e-6, atol=1e-6)
    error = (expanded - sequential).abs().amax(dim=(1, 2))
    assert torch.all(error[1:] > 1)
    print(json.dumps({
        "device": "cpu", "cache_mode": "SWA only", "verification_rows": 5,
        "grouped_matches_sequential": True,
        "first_expanded_row_matches_sequential": True,
        "expanded_absolute_error_by_row": error.tolist(),
        "compressed_state_and_acl_graph_tested": False,
    }, indent=2))


if __name__ == "__main__":
    main()
