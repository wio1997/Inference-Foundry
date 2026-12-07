"""Verify the mounted model method's QLI dispatch, offsets and cache lifetime."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def check_model_method(source, use_v3, ratio):
    tree = ast.parse(source.read_bytes(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Csa2AttentionBackend")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_run_native_indexer")
    scope = {"torch": torch, "_ENABLE_NATIVE_QLI_V3": use_v3}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    dispatch = scope[method.name]

    calls = []
    dense = object()
    outputs = torch.tensor([[[0, 1, -1]]] * 6, dtype=torch.int32)
    counts = None
    block_ids = None
    sparse = None

    def prepare(*args):
        calls.append("dense_metadata")
        assert args[-1] == ratio and args[0].tolist() == [0, 1, 6]
        assert args[1].tolist() == [1024, 768]
        return dense

    def prepare_sparse(*args):
        nonlocal sparse
        calls.append("sparse_metadata")
        assert args[3] is counts and args[-1] == ratio
        sparse = object()
        return sparse

    def submit(*args):
        nonlocal counts, block_ids
        assert args[0].dtype == torch.int8 and args[3].dtype == torch.float16
        assert args[-4] == ratio
        mode = args[-3]
        calls.append(mode)
        if mode == 2:
            assert args[9] is (sparse if use_v3 else dense)
            assert args[10] is block_ids
            if use_v3:
                assert args[11] is counts
        else:
            assert args[9] is dense and args[10] is None
            if use_v3:
                assert args[11] is None
        if mode == 1:
            block_ids = torch.ones(6, 1, 8, dtype=torch.int32)
            counts = torch.full((6, 1), 8, dtype=torch.int32)
        return (outputs, block_ids, counts) if use_v3 else (outputs, block_ids)

    ops = SimpleNamespace(quant_lightning_indexer_v2_metadata=prepare, quant_lightning_indexer_v2_metadata_va=prepare,
                          quant_sparse_lightning_indexer_metadata=prepare_sparse, quant_lightning_indexer_v2=submit,
                          quant_lightning_indexer_v3=submit)
    backend = SimpleNamespace(_prepare_v41_native_indexer=lambda: ops, index_n_heads=32, index_head_dim=128,
                              index_topk=3, sliding_window=128, candidate_source_layer_id=2,
                              candidate_topk_blocks=64, candidate_block_size=8, _v41_native_qli_witness=None)
    shared = SimpleNamespace(compress_ratio=ratio, index_cache=torch.ones(8, 128, 1, 128, dtype=torch.int8),
                             index_scale=torch.ones(8, 128, 1, dtype=torch.float16),
                             index_block_table=torch.arange(8).repeat(2, 1), native_indexer_metadata=None,
                             native_candidate_blocks=None, native_candidate_lengths=None,
                             native_sparse_indexer_metadata=None)
    metadata = SimpleNamespace(actual_seq_lengths_query=torch.tensor([0, 1, 6], dtype=torch.int32),
                               seq_lens=torch.tensor([1024 * ratio, 768 * ratio + ratio - 1], dtype=torch.int32))
    query = torch.ones(6, 32, 128, dtype=torch.bfloat16)
    weights = torch.ones(6, 32, dtype=torch.bfloat16)
    for layer in (0, 2, 3, 4, 2, 3):
        result = dispatch(backend, layer, query, weights, metadata, [1, 5], shared)
        assert result[0, 0].tolist() == [129, 130, -1]
        assert result[1, 4].tolist() == [133, 134, -1]
        assert torch.all(result[0, 1:] == -1)

    expected = ["dense_metadata", 3, 1, "sparse_metadata", 2, 2, 1, "sparse_metadata", 2] if use_v3 else [
        "dense_metadata", 3, 1, 2, 2, 1, 2]
    if calls != expected:
        raise ValueError(f"Unexpected C{ratio} QLI dispatch: {calls}")
    return {"ratio": ratio, "version": 3 if use_v3 else 2, "calls": calls, "padding_and_offsets_exact": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps([check_model_method(args.source, use_v3, ratio)
                      for use_v3 in (False, True) for ratio in (1, 2)], indent=2))
