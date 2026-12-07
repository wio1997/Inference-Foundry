"""Check the measured DSA fill method and replay-stable fused EP routing."""

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from check_xllm_fused_ep_layout import Gather, extract_layout
from prepare_xllm_fused_ep_decode import prepare_decode, prepare_model, prepare_static
from xllm_fused_ep_decode import run_decode


def extract(owner, name, node_type, namespace):
    root = ast.parse(owner)
    member, = [n for n in ast.walk(root) if isinstance(n, node_type) and getattr(n, "name", "") == name]
    module = ast.parse("from __future__ import annotations")
    module.body.append(member)
    exec(compile(ast.fix_missing_locations(module), name, "exec"), namespace)
    return namespace[name]


def verify_fill(static_class, fill):
    common = dict(slot_mapping=torch.full((20,), -1),
                  paged_kv_indptr=torch.empty(0), paged_kv_indices=torch.empty(0),
                  paged_kv_last_page_len=torch.empty(0), max_query_len=5, num_requests=4,
                  dsa_graph_token_capacity=65536)
    static = static_class(**common)
    assert static.dsa_fused_ep_live_mask is None
    mask = torch.empty((20,), dtype=torch.bool)
    static.dsa_fused_ep_live_mask = mask
    pointer = mask.data_ptr()
    entry = SimpleNamespace(static_metadata=static, batch_size=20,
                            static_input_ids=torch.empty(20, dtype=torch.int32),
                            static_positions=torch.empty(20, dtype=torch.int32))
    runner = SimpleNamespace(dp_size=4, dp_rank=2, _fill_graph_dsa_positions=lambda *_: None,
                             _fill_dsa_block_tables=lambda *_: None)
    for raw in (20, 5, 0, 15, 20):
        meta = SimpleNamespace(raw_dp_execution_token_counts=[20, 15, raw, 0],
                               kv_seq_lens_host_values=[4096] * (raw // 5),
                               new_cache_slots_host_values=None)
        values = torch.arange(raw, dtype=torch.int32)
        fill(runner, entry, values, values, meta)
        assert static.dsa_fused_ep_live_mask.data_ptr() == pointer
        assert mask.tolist() == ([True] * raw + [False] * (20 - raw))
        assert static.slot_mapping.tolist() == [-1] * 20
        assert entry.static_positions[0].item() == 0
    return mask


def verify_moe(parallel, active):
    gather = Gather()
    layout = extract_layout(parallel, gather)
    shape = (20, 20, 20, 20)
    inp = torch.arange(20, dtype=torch.bfloat16).view(-1, 1)
    captured = []

    def router(x, ids):
        assert ids is None
        return torch.ones((x.shape[0], 6)), torch.zeros((x.shape[0], 6), dtype=torch.int32)

    def dispatch(x, w1, w2, ids, s1, s2, weights, mask, group, capacity, clamp):
        captured.extend(mask.tolist())
        assert x.shape[0] == 5 and capacity == 480 and group == "ep" and clamp == 10
        return torch.where(mask.unsqueeze(1), x * 2, 999), None

    moe = SimpleNamespace(topk=6, cfg=SimpleNamespace(ep_size=16, swiglu_limit=10), experts_w13=None,
                          experts_w2=None, _task18_fused_scales=(None, None), _route_expert_rows=router,
                          _shared_expert_output=lambda x: x)
    for count in (20, 5, 0, 15):
        captured.clear()
        active[:count].fill_(True)
        active[count:].zero_()
        expected = inp + torch.where(active.unsqueeze(1), inp * 2, 0)
        gather.shards = list(expected.split(5))
        for tp_rank in range(4):
            shard = layout.from_dp(20, 4, tp_rank, 4, 0, shape)
            result = run_decode(moe, inp, shard, active, "ep", dispatch)
            assert torch.equal(result, expected)
        assert captured == [True] * count + [False] * (20 - count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "static", "decode", "parallel"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    model = prepare_model(args.model.read_bytes())
    compile(model, "measured_model_with_dsa_decode.py", "exec")
    static = extract(prepare_static(args.static.read_bytes()), "StaticGraphAttentionMetadata", ast.ClassDef,
                     dict(torch=torch, dataclass=dataclass))
    fill = extract(prepare_decode(args.decode.read_bytes()), "_fill_dsa_request_entry", ast.FunctionDef,
                   dict(torch=torch))
    mask = verify_fill(static, fill)
    verify_moe(args.parallel, mask)
    print("Real DSA replay fill preserved mask storage and unique EP routes across 20/5/0/15/20 rows.")
