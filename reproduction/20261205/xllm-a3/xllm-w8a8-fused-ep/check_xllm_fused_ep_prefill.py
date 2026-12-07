"""Check the actual-model graft and the global fused EP tiling contract."""

import argparse
import ast
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from check_xllm_fused_ep_layout import Gather, extract_layout
from prepare_xllm_fused_ep_prefill import prepare
from xllm_fused_ep_prefill import prefill_counts, run_prefill, tile_capacities


def compare_capacities():
    generator = random.Random(16241)
    for _ in range(64):
        counts = [generator.randint(1, 2048) for _ in range(4)]
        raw = [generator.randint(0, n) for n in counts]
        rows = (max(counts) + 3) // 4
        tile = generator.randint(1, 300)
        expected = [0] * ((rows + tile - 1) // tile)
        for count, valid in zip(counts, raw, strict=True):
            shard = (count + 3) // 4
            for row in range(valid):
                expected[(row % shard) // tile] += 6
        assert tile_capacities(counts, raw, 4, rows, tile, 6) == expected


def compare_admission():
    meta = SimpleNamespace(dp_execution_token_counts=[4, 20, 32, 8],
                           raw_dp_execution_token_counts=[0, 17, 32, 0],
                           dp_is_decode=[True, False, True, False])
    for local_target_verify in (False, True):
        meta.is_target_verify = local_target_verify
        assert prefill_counts(meta, 4, False) == ((4, 20, 32, 8), (0, 17, 32, 0))
    assert prefill_counts(meta, 4, True) is None
    meta.dp_is_decode = [True] * 4
    assert prefill_counts(meta, 4, False) is None
    meta.raw_dp_execution_token_counts = [5, 17, 32, 0]
    assert prefill_counts(meta, 4, False) is None


def extract_methods(source, scope):
    root = ast.parse(source)
    cls, = [node for node in root.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4MoE"]
    selected = ["forward", "_route_expert_rows"]
    module = ast.parse("from __future__ import annotations")
    module.body.extend(n for n in cls.body if getattr(n, "name", "") in selected)
    exec(compile(ast.fix_missing_locations(module), "measured_moe", "exec"), scope)
    return scope


def compare_runtime(model, parallel):
    source = prepare(model.read_bytes())
    gather = Gather()
    layout_cls = extract_layout(parallel, gather)
    raw, counts = (5, 0, 4, 16), (5, 5, 8, 16)
    meta = SimpleNamespace(raw_dp_execution_token_counts=raw, dp_execution_token_counts=counts,
                           dp_is_decode=[True, True, False, False])
    gate_calls = []

    def gate_op(**kwargs):
        gate_calls.append(kwargs)
        shape = (kwargs["x"].shape[0], 6)
        return torch.ones(shape), torch.zeros(shape, dtype=torch.int32), None

    scope = extract_methods(source, {
        "torch": torch,
        "dp_gather_tokens": lambda local, *_: (local, SimpleNamespace(scatter=lambda output: output)),
        "get_forward_context": lambda: SimpleNamespace(metadata=meta),
        "in_acl_graph": lambda: False,
        "kernels": SimpleNamespace(moe_gating_top_k_hash=gate_op),
    })
    # Use the reshaped route function from the actual selected file.
    moe = SimpleNamespace(
        _task18_fused_scales=None, _task18_fused_tile_rows=2,
        hash_layer=False, dp_size=4, dp_rank=3, moe_tp_size=1, w4a8_dynamic=False,
        cfg=SimpleNamespace(model_type="deepseek_v41", tp_size=4, swiglu_limit=10),
        topk=6, routed_scaling=2.5, scoring_func="sqrtsoftplus",
        gate=lambda value: value.float(), _forward_gathered_experts=lambda value, _: value + 2,
        _shared_expert_output=lambda value: value,
    )
    input_rows = torch.arange(16, dtype=torch.bfloat16).view(-1, 1)
    assert torch.equal(scope["forward"](moe, input_rows), input_rows + 2)
    moe._route_expert_rows = lambda hidden, ids: scope["_route_expert_rows"](moe, hidden, ids)
    moe._task18_fused_scales = (None, None)
    moe.experts_w13 = moe.experts_w2 = None
    present = []

    def dispatch(rows, weight1, weight2, ids, scale1, scale2, probabilities, active, group, cap, swiglu):
        present.append((rows.shape[0], cap))
        assert group == "ep" and swiglu == 10 and bool((probabilities == 1).all())
        assert cap % 6 == 0
        return rows * 2, None

    layout = layout_cls.from_dp(16, 4, 3, 4, 3, counts)
    gather.shards = list((input_rows * 3).split(4))
    result = run_prefill(moe, input_rows, layout, counts, raw, "ep", dispatch)
    assert torch.equal(result, input_rows * 3)
    assert present == [(2, 102), (2, 48)]
    assert len(gate_calls) == 1
    assert gate_calls[0]["routed_scaling_factor"] == 2.5 and gate_calls[0]["renorm"] == 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("parallel", type=Path)
    args = cli.parse_args()
    compare_capacities()
    compare_admission()
    compare_runtime(args.model, args.parallel)
    print("Measured-model gate/fallback, mixed-rank agreement and 64 token-tiling cases passed.")
