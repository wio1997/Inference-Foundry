"""Verify that the integrated native index is visible in V4.1 reuse layers."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from probe_grouped_qli import BLOCK, CONTEXT, DIM, HEADS, TOPK, WINDOW, CANDIDATE_BLOCK_SIZE, CANDIDATE_TOPK_BLOCKS, ReferenceOps


def functions(path, messages):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    backend = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Csa2AttentionBackend")
    names = {"_run_native_indexer", "_run_indexer", "execute_csa2_layer"}
    methods = [node for node in backend.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in methods} == names
    sys_globals = {"torch": torch, "apply_interleaved_rope": lambda query, *unused: query,
                   "_get_layer_cache_tensor": lambda *unused: None, "logger": SimpleNamespace(info=messages.append)}
    compiled = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(compiled), str(path), "exec"), sys_globals)
    return (sys_globals["_run_native_indexer"], sys_globals["_run_indexer"], sys_globals["execute_csa2_layer"])


def check(methods, messages, ratio, widths):
    native, indexer, execute = methods
    lengths = [CONTEXT * ratio, (CONTEXT - 32) * ratio + ratio - 1]
    offsets = torch.tensor([0, widths[0], sum(widths)], dtype=torch.int32)
    slots = CONTEXT // BLOCK
    dsa = SimpleNamespace(actual_seq_lengths_query=offsets, seq_lens=torch.tensor(lengths, dtype=torch.int32),
                          seq_lens_q_host=widths, block_tables=[1], slot_mappings=[])
    shared = SimpleNamespace(compress_ratio=ratio,
                             index_cache=torch.ones((slots, BLOCK, 1, DIM), dtype=torch.int8),
                             index_scale=torch.ones((slots, BLOCK, 1), dtype=torch.float16),
                             index_block_table=torch.arange(slots, dtype=torch.int32).repeat(2, 1),
                             native_indexer_metadata=None, native_candidate_blocks=None, topk_idxs=None)
    ops = ReferenceOps(lengths, widths)
    backend = SimpleNamespace(_prepare_v41_native_indexer=lambda: ops, index_n_heads=HEADS,
                              index_head_dim=DIM, index_topk=TOPK, sliding_window=WINDOW,
                              candidate_source_layer_id=2, candidate_topk_blocks=CANDIDATE_TOPK_BLOCKS,
                              candidate_block_size=CANDIDATE_BLOCK_SIZE, _v41_shared=shared,
                              _kv_caches={4: SimpleNamespace(swa=None)}, _v41_native_qli_witness=set())
    backend._run_native_indexer = lambda *args: native(backend, *args)
    backend._current_forward_metadata = lambda: SimpleNamespace(dsa_metadata=dsa)
    backend._resolve_cache_mapping = lambda *args: SimpleNamespace(ori_cache_idx=0)
    query = torch.ones((sum(widths), HEADS, DIM), dtype=torch.bfloat16)
    ctx = SimpleNamespace(qr=query, x=query, positions=None, cos_sin_cache=None)
    for layer_id in (2, 3):
        layer = SimpleNamespace(layer_id=layer_id, indexer_query=lambda value: value,
                                indexer_weights=lambda value: value[..., 0])
        indices = indexer(backend, layer, ctx, dsa, widths, dsa.seq_lens, shared)
        assert indices is shared.topk_idxs, f"Native layer {layer_id} did not publish its Top-K result"
    assert ops.modes == [1, 2]
    reused = []
    backend._csa2_attention = lambda q, kv, layer, dsa, q_lens, ctx_lens, topk, shared: reused.append(topk) or q
    layer = SimpleNamespace(layer_id=4, _csa2_ctx=ctx,
                            mode=SimpleNamespace(is_full=False, is_reindex=False, is_reuse=True, compress_ratio=ratio))
    assert execute(backend, query, None, layer) is query
    assert len(reused) == 1 and reused[0] is indices
    if messages is not None:
        assert len(messages) == 1
        assert f"ratio={ratio} rows={sum(widths)}" in messages[0]
        assert "index_dtype=torch.int8 scale_dtype=torch.float16" in messages[0]
        messages.clear()
    return {"ratio": ratio, "query_widths": widths, "source_consumer_and_reuse_passed": True,
            "native_witness_checked": messages is not None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    messages = []
    methods = functions(args.source, messages)
    output = [check(methods, messages, ratio, widths) for ratio in (1, 2) for widths in ([1, 1], [1, 5])]
    print(json.dumps({"scope": "Actual model indexer and reuse entry methods with causal mocked QLI on CPU",
                      "input_source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "cases": output}, indent=2))
