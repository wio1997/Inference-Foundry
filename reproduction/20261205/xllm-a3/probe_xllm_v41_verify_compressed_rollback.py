#!/usr/bin/env python3
"""Check actual CSA2 eager C1/C2 visibility and cache writes after partial verification."""

import argparse
import json
import sys
from types import ModuleType, SimpleNamespace

import torch
import xllm.python as runtime

# The fixture should fail if any native device-only operator is called.
kernels = ModuleType("xllm.python.kernels")
runtime.kernels = kernels
sys.modules[kernels.__name__] = kernels

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa2_attention import Csa2AttentionBackend, Csa2LayerContext
from xllm.python.model_executor.forward_context import ForwardContext, forward_context


WINDOW = 8
DIM = 32
VERIFY_WIDTH = 5
SWA_TABLE = torch.tensor([[5, 1, 6]], dtype=torch.int32)
COMPRESSED_TABLE = torch.tensor([[3]], dtype=torch.int32)


class TestExecution:
    """Thin layer fixture around the shipped CSA2 forward and CPU tensor caches."""

    def __init__(self, ratio):
        self.ratio = ratio
        self.backend = Csa2AttentionBackend(
            compress_ratios=[ratio], sliding_window=WINDOW, n_layers=1,
            num_heads=1, index_topk=3, index_n_heads=1, index_head_dim=DIM,
            rope_head_dim=DIM, device=torch.device("cpu"), dtype=torch.float32,
            kv_source_layer_ids=[0], index_source_layer_ids=[0],
            candidate_source_layer_id=0, candidate_topk_blocks=4, candidate_block_size=2,
        )
        self.cache = LayerCache(
            key=torch.full((4, 128, DIM), 50.0),
            index=torch.full((4, 128, DIM), 60.0),
            value=None,
            swa=torch.full((7, WINDOW, DIM), 70.0),
            compress_kv_state=torch.full((7, WINDOW, DIM), 80.0) if ratio == 2 else None,
            compress_score_state=torch.full((7, WINDOW, DIM), 90.0) if ratio == 2 else None,
        )
        self.backend.bind_kv_caches([self.cache])
        angles = torch.outer(torch.arange(64), 0.47 ** (torch.arange(DIM // 2) / 8))
        self.rope = torch.cat((angles.cos(), angles.sin()), dim=-1)
        self.layer = SimpleNamespace(
            layer_id=0, mode=SimpleNamespace(compress_ratio=ratio, is_full=True),
            indexer=SimpleNamespace(owns_k=True),
            compress_kv_score=lambda x: (x * 0.75, x * 0.03125),
            compress_rmsnorm=lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5),
            indexer_key=lambda x: x,
            indexer_query=lambda qr: qr.unsqueeze(1),
            indexer_weights=lambda x: torch.ones((x.size(0), 1), dtype=x.dtype),
        )

    def step(self, start, values, *, graph_layout=False):
        length = values.size(0)
        end = start + length
        pos = torch.arange(start, end)
        dsa = self.backend._builder.build(
            [SWA_TABLE, COMPRESSED_TABLE], [end], [length], pos,
            is_prefill=start == 0, is_chunked_prefill=length > 1 and start > 0,
            enable_graph=graph_layout,
        )
        if graph_layout:
            dsa.graph_token_capacity = 64
        metadata = SimpleNamespace()
        self.backend.reset_forward(metadata)
        metadata.dsa_metadata = dsa
        self.layer._csa2_ctx = Csa2LayerContext(values, values * 0.5, pos, self.rope)
        context = ForwardContext(self.backend, values.device, metadata, [self.cache])
        with forward_context(context):
            output = self.backend.execute_csa2_layer(
                (values * 0.375).unsqueeze(1), values * 0.25, self.layer,
            )
        topk = self.backend._v41_shared.topk_idxs[0] - (WINDOW + length)
        valid = topk >= 0
        groups_visible = ((pos + 1) // self.ratio).unsqueeze(-1)
        assert ((topk < groups_visible) | ~valid).all()
        return output

    def assert_current_cache_equals(self, other, end):
        committed = end // self.ratio
        key_block = int(COMPRESSED_TABLE[0, 0])
        for field in ("index", "key"):
            a = getattr(self.cache, field)[key_block, :committed]
            b = getattr(other.cache, field)[key_block, :committed]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for pos in range(max(0, end - WINDOW), end):
            block = int(SWA_TABLE[0, (pos // WINDOW) % SWA_TABLE.size(1)])
            row = pos % WINDOW
            torch.testing.assert_close(self.cache.swa[block, row], other.cache.swa[block, row], rtol=0, atol=0)
        if self.ratio == 2 and end % self.ratio:
            parked = end - 1
            block = int(SWA_TABLE[0, (parked // WINDOW) % SWA_TABLE.size(1)])
            for field in ("compress_kv_state", "compress_score_state"):
                a = getattr(self.cache, field)[block, parked % WINDOW]
                b = getattr(other.cache, field)[block, parked % WINDOW]
                torch.testing.assert_close(a, b, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-layout", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(32401)
    prefix_tokens = torch.randn(24, DIM, generator=generator)
    proposals = torch.randn(VERIFY_WIDTH, DIM, generator=generator)
    revised = torch.randn(VERIFY_WIDTH, DIM, generator=generator)
    comparisons = []
    max_abs_error = 0.0
    for ratio in (1, 2):
        for prefix in (7, 8, 15, 16, 23, 24):
            for accepted in range(1, VERIFY_WIDTH + 1):
                dirty = TestExecution(ratio)
                clean = TestExecution(ratio)
                dirty.step(0, prefix_tokens[:prefix])
                clean.step(0, prefix_tokens[:prefix])
                original = dirty.step(prefix, proposals, graph_layout=args.graph_layout)
                expected = torch.cat([
                    clean.step(prefix + offset, proposals[offset : offset + 1])
                    for offset in range(accepted)
                ])
                torch.testing.assert_close(original[:accepted], expected, rtol=1e-5, atol=1e-6)
                end = prefix + accepted
                dirty.assert_current_cache_equals(clean, end)
                actual = dirty.step(end, revised, graph_layout=args.graph_layout)
                expected = torch.cat([
                    clean.step(end + offset, revised[offset : offset + 1])
                    for offset in range(VERIFY_WIDTH)
                ])
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                dirty.assert_current_cache_equals(clean, end + VERIFY_WIDTH)
                max_abs_error = max(max_abs_error, float((actual - expected).abs().max()))
                comparisons.append({"compression": ratio, "prefix": prefix, "accepted": accepted})
    print(json.dumps({
        "device": "cpu", "verification_width": VERIFY_WIDTH,
        "graph_metadata_mode": args.graph_layout,
        "comparisons": comparisons, "max_output_absolute_error": max_abs_error,
        "visible_caches_and_partial_C2_state_exact": True,
        "graph_allocator_and_device_tested": False,
    }, indent=2))


if __name__ == "__main__":
    main()
