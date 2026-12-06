#!/usr/bin/env python3
"""Exercise the CSA2 ACL runner's request-row layout without capturing a device graph."""

import json
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
import xllm.python as runtime

kernels = ModuleType("xllm.python.kernels")
runtime.kernels = kernels
sys.modules[kernels.__name__] = kernels

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa2_attention import Csa2AttentionBackend
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner
from xllm.python.models.deepseek_v41 import V41_QUANT_ASCEND


WIDTH = 5
COUNTS = (5, 10, 0, 15)
PAGE = 128


def create_runner(rank):
    cpu = torch.device("cpu")
    backend = Csa2AttentionBackend(
        compress_ratios=[1, 2], sliding_window=PAGE, n_layers=2, num_heads=1,
        index_topk=8, index_n_heads=2, index_head_dim=32, rope_head_dim=32,
        device=cpu, dtype=torch.float32, kv_source_layer_ids=[0, 1],
        index_source_layer_ids=[0, 1], candidate_source_layer_id=0,
        candidate_topk_blocks=4, candidate_block_size=8, max_model_len=270336,
        quant_mode=V41_QUANT_ASCEND, graph_backend="aclgraph", grouped_target_verify=True,
    )
    runner = DecodeAclGraphRunner(
        nn.Identity(), backend, cpu, max_batch=80, max_model_len=270336,
        dp_size=4, dp_rank=rank, num_decode_tokens_per_req=WIDTH,
    )
    cache = LayerCache(key=None, value=None, swa=torch.zeros(8, PAGE, 32))
    runner.bind_layer_caches([cache, cache])
    backend.bind_kv_caches([cache, cache])
    return runner


def native_metadata(rank, offset=0, *, phases=(1, 1, 1, 1)):
    active_tokens = COUNTS[rank]
    requests = active_tokens // WIDTH
    lengths = [23 + 2 * row + offset for row in range(requests)]
    token_ids = torch.arange(max(active_tokens, WIDTH), dtype=torch.int32) + 1
    positions = torch.tensor(
        [pos for end in lengths for pos in range(end - WIDTH, end)] or [1] * WIDTH,
        dtype=torch.int32,
    )
    tables = tuple(
        torch.full((requests, 1), rank + group + 1, dtype=torch.int32) for group in range(3)
    ) if requests else ()
    slots = [int(tables[0][row, 0]) * PAGE + pos for row, end in enumerate(lengths) for pos in range(end - WIDTH, end)]
    meta = SimpleNamespace(
        is_prefill=False,
        # The C++ dummy may carry a synthetic width-five block and have
        # is_dummy=false even though the raw execution count is zero.
        is_dummy=False,
        is_chunked_prefill=True,
        dp_is_decode=phases,
        raw_dp_execution_token_counts=COUNTS,
        dp_execution_token_counts=tuple(count or WIDTH for count in COUNTS),
        dp_global_kv_max_seq_lens=(20, 22, 0, 24),
        q_seq_lens_host=torch.full((requests,), WIDTH, dtype=torch.int32),
        kv_seq_lens_host_values=lengths,
        kv_cu_seq_lens=None,
        multi_block_tables=tables,
        new_cache_slots_host_values=slots,
    )
    return meta, token_ids, positions


def expected_slots(metadata, padding):
    return metadata.new_cache_slots_host_values + [-1] * (padding - len(metadata.new_cache_slots_host_values))


def main():
    torch.set_num_threads(1)
    records = []
    shared_key = None
    for rank in range(4):
        runner = create_runner(rank)
        meta, tokens, positions = native_metadata(rank)
        prepared = runner.prepare_execution(tokens, meta)
        assert prepared is not None and prepared.dsa_request_layout
        assert (prepared.padded_batch_size, prepared.padded_num_requests) == (20, 4)
        key = runner._request_graph_key(tokens, prepared)
        if shared_key is None:
            shared_key = key
        assert key == shared_key
        entry = runner._allocate_entry(tokens, prepared, None)
        runner._fill_entry(entry, tokens, positions, meta, None, decode_metadata=None)
        static = entry.static_metadata
        assert static.q_seq_lens_host.tolist() == [WIDTH] * 4
        assert len(static.multi_block_tables) == 3
        assert all(table.size(0) == 4 for table in static.multi_block_tables)
        assert static.slot_mapping.tolist() == expected_slots(meta, 20)
        assert entry.static_input_ids[COUNTS[rank]:].count_nonzero().item() == 0

        backend = runner.attention_backend
        dsa = backend._build_dsa_metadata_for_forward(static)
        static.dsa_metadata = dsa
        metadata_slots = dsa.slot_mappings[0][-1]
        initial_pointer = metadata_slots.data_ptr()
        assert dsa.seq_lens_q_host == [WIDTH] * 4
        assert metadata_slots.tolist() == expected_slots(meta, 20)
        refreshed, next_tokens, next_positions = native_metadata(rank, offset=1)
        runner._fill_entry(entry, next_tokens, next_positions, refreshed, None, decode_metadata=None)
        backend.prepare_graph_replay(static)
        assert static.dsa_metadata is dsa
        assert metadata_slots.data_ptr() == initial_pointer
        assert metadata_slots.tolist() == expected_slots(refreshed, 20)
        assert dsa.seq_lens.tolist() == refreshed.kv_seq_lens_host_values + [0] * (4 - COUNTS[rank] // WIDTH)
        mixed, mixed_tokens, _ = native_metadata(rank, phases=(1, 0, 1, 1))
        assert runner.prepare_execution(mixed_tokens, mixed) is None
        records.append({
            "dp_rank": rank, "actual_query_tokens": COUNTS[rank],
            "captured_request_rows": static.num_requests,
            "actual_request_width": WIDTH, "stable_slot_mapping_after_refresh": True,
        })
    print(json.dumps({
        "device": "cpu", "fixed_dp_group_layouts": records,
        "idle_dp_padding_inert": True, "mixed_dp_rejected_consistently": True,
        "actual_acl_capture_or_replay": False,
    }, indent=2))


if __name__ == "__main__":
    main()
