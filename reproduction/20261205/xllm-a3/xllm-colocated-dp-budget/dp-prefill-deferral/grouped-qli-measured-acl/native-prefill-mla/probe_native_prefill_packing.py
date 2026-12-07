"""Check the model's packed SWA sequence and native MLA call wiring on CPU."""

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


NAMES = {"_NativePrefillSwaLayout", "_cache_slots", "_plan_native_prefill_swa", "_pack_native_prefill_swa"}


def load_methods(source):
    tree = ast.parse(source.read_bytes(), filename=str(source))
    nodes = [node for node in tree.body if getattr(node, "name", "") in NAMES]
    backend = next(node for node in tree.body if getattr(node, "name", "") == "Csa2AttentionBackend")
    nodes.append(next(node for node in backend.body if getattr(node, "name", "") == "_native_compressed_prefill"))
    scope = {"torch": torch, "dataclass": dataclass}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    return scope["_native_compressed_prefill"]


def case(method, ratio, widths, lengths):
    gen = torch.Generator().manual_seed(4301 + ratio)
    block, heads, dim, window = 128, 16, 512, 128
    q = torch.zeros((sum(widths), heads, dim), dtype=torch.bfloat16)
    ring = torch.randn((11, block, 1, dim), generator=gen).bfloat16()
    table = torch.tensor([[2, 6, 7, 3], [5, 1, 8, 4]], dtype=torch.int32)
    current = torch.randn((sum(widths), dim), generator=gen).bfloat16()
    raw_topk = torch.zeros(sum(widths), 1, 512, dtype=torch.int32)
    cmp_table = torch.tensor([[2, 0, 3], [1, 6, 4]], dtype=torch.int32)
    committed = torch.tensor([length // ratio for length in lengths], dtype=torch.int32)
    residual = torch.tensor([length % ratio for length in lengths], dtype=torch.int32) if ratio == 2 else None
    compact_lengths = [min(window - 1, kv - q) + q for q, kv in zip(widths, lengths, strict=True)]
    offsets = torch.tensor([0, widths[0], sum(widths)], dtype=torch.int32)
    token_offset = 0
    reference = []
    for seq, (width, length) in enumerate(zip(widths, lengths, strict=True)):
        end = length - width
        begin = max(0, end - window + 1)
        history = [ring[table[seq, (pos // block) % table.size(1)], pos % block, 0] for pos in range(begin, end)]
        reference.append(torch.stack([*history, *current[token_offset:token_offset + width]]))
        token_offset += width
    state = {"meta_calls": 0, "attention_calls": 0}

    def meta(q_offsets, swa_lengths, cmp_lengths, tail, *args):
        state["meta_calls"] += 1
        assert q_offsets is offsets and cmp_lengths is committed and tail is residual
        assert swa_lengths.tolist() == compact_lengths
        assert args == (heads, dim, max(widths), max(compact_lengths), max(lengths)//ratio, 512, ratio, window)
        return torch.zeros(32, dtype=torch.int32)

    def attention(query, sliding, swa_table, q_offsets, swa_lengths, compressed, key_table, selected,
                  cmp_lengths, tail, sinks, tiling, scale, kind, size):
        state["attention_calls"] += 1
        assert q_offsets is offsets and selected is raw_topk and key_table is cmp_table
        assert cmp_lengths is committed and tail is residual and (scale, kind, size)==(dim**-0.5, ratio, window)
        assert swa_lengths.tolist()==compact_lengths
        for seq, length in enumerate(compact_lengths):
            pages = (length + block - 1) // block
            indices = swa_table[seq, :pages].long()
            rows = sliding.index_select(0, indices).view(-1, dim)
            assert torch.equal(rows[:length], reference[seq])
            assert not bool(rows[length:].any())
        return torch.zeros_like(query)

    ops = SimpleNamespace(prepare_ascendc_v41_mla=lambda: None, sparse_flash_mla=attention, sparse_flash_mla_metadata=meta)
    backend = SimpleNamespace(_prepare_v41_native_indexer=lambda: ops, _v41_native_mla_ready=False, sliding_window=window)
    shared = SimpleNamespace(compress_ratio=ratio, native_prefill_swa={}, native_prefill_mla_metadata={},
                             native_indexer_metadata={ratio:(committed,residual,None)},
                             native_compressed_topk=raw_topk, key_cache=ring, key_block_table=cmp_table)
    dsa = SimpleNamespace(_v41_prefill_kv_lens=lengths, actual_seq_lengths_query=offsets)
    for _ in range(2):
        value = method(backend, q, current, dsa, widths, shared, ring, table, torch.zeros(heads))
        assert value.shape == q.shape
    assert state == {"meta_calls": 1, "attention_calls": 2}
    return {"ratio": ratio, "widths": widths, "contexts": lengths, "ring_wrap_exact": True,
            "raw_compressed_ids_preserved": True, "metadata_reused_across_layers": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    method = load_methods(args.source)
    reports = [case(method, ratio, widths, lengths) for ratio in (1, 2)
               for widths, lengths in (([130, 258], [33001, 66739]), ([64, 129], [65687, 262143]))]
    print(json.dumps({"scope":"CPU packing and the real native MLA call site with stubbed device operation",
                      "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "cases": reports}, indent=2))
