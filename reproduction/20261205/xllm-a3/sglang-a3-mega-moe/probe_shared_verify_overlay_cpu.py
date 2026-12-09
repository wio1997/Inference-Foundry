"""Exercise the two changed SGLang methods against lightweight CPU fixtures."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch


def method(path, name, scope):
    parsed = ast.parse(path.read_text())
    selected, = (item for item in ast.walk(parsed) if isinstance(item, ast.FunctionDef) and item.name == name)
    for a in (*selected.args.posonlyargs, *selected.args.args, *selected.args.kwonlyargs):
        a.annotation = None
    selected.returns = None
    isolated = ast.Module(body=[selected], type_ignores=[])
    exec(compile(isolated, str(path), "exec"), scope)
    return scope[name]


def check_routed_dispatch(generated):
    h, k = 5120, 6
    invoke = method(generated / "sglang_mega_moe_routed.py", "__call__", {
        "torch": torch, "HIDDEN": h, "TOP_K": k, "MAX_ROWS": 2048, "CLAMP": 10.0,
    })
    source = torch.ones((2, h), dtype=torch.bfloat16)
    topk = NS(topk_ids=torch.arange(2 * k).view(2, k), topk_weights=torch.full((2, k), 0.25))
    captures = []

    def dispatch(hidden, ids, probs, up, down, context, **kwargs):
        captures.append((hidden, ids, probs, kwargs))
        return hidden, None

    adapter = NS(banks=((), (), (), ()), dispatch=dispatch, context=None, top_k=k)
    shared = {"shared_expert_quant_out_dtype": torch.int8}
    result = invoke(adapter, source, topk, dispatch_rows=8, shared_args=shared, routed_scale=2.5)
    hidden, ids, probs, kwargs = captures[-1]
    assert hidden.shape == (8, h) and ids.shape == (8, k)
    assert torch.equal(result, source) and (probs[:2] == 0.625).all().item()
    assert torch.count_nonzero(probs[2:]).item() == 0
    assert kwargs["x_active_mask"].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert kwargs["shared_expert_quant_out_dtype"] == torch.int8
    assert (topk.topk_weights == 0.25).all().item()
    invoke(adapter, source, topk, dispatch_rows=8)
    assert "shared_expert_quant_out_dtype" not in captures[-1][3]
    assert (captures[-1][2][:2] == 0.25).all().item()
    adapter.top_k = 3
    draft = NS(topk_ids=topk.topk_ids[:, :3], topk_weights=topk.topk_weights[:, :3])
    invoke(adapter, source, draft, dispatch_rows=8)
    assert captures[-1][1].shape == captures[-1][2].shape == (8, 3)


def check_model_hook(generated):
    invoke = method(generated / "deepseek_v2.py", "forward_deepep", {
        "get_is_capture_mode": lambda: False,
        "_scale_routed_and_add_shared": lambda routed, shared, **kw: (routed, shared, kw),
        "envs": NS(SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=NS(get=lambda: False)),
    })
    seen = []

    class Shared:
        def __init__(self, rows):
            self.rows = rows

        def graph_dispatch_rows(self):
            return self.rows

        def __call__(self, hidden, topk, *, dispatch_rows):
            seen.append(("fused", dispatch_rows, hidden.shape[0], topk))
            return "joint"

    class TopK:
        def __call__(self, hidden, logits, **kwargs):
            return "topk"

        def empty_topk_output(self, device):
            return "empty"

    def existing_shared(hidden):
        seen.append("separate_shared")
        return "shared"

    layer = NS(
        _fuse_shared_experts_inside_sbo=False, is_nextn=False, num_fused_shared_experts=0,
        alt_stream=None, routed_scaling_factor=2.5, routed_scaling_factor_fused_in_topk=False,
        gate=lambda hidden, **kwargs: None, topk=TopK(),
        experts=lambda **kwargs: "routed", _forward_shared_experts=existing_shared,
    )
    hidden = torch.ones((2, 5120), dtype=torch.bfloat16)
    assert invoke(layer, hidden, None) == ("routed", "shared", {
        "routed_scaling_factor": 2.5, "fused_in_topk": False,
    })
    layer.task18_shared_verify_expert = Shared(20)
    assert invoke(layer, hidden, None) == "joint"
    assert invoke(layer, hidden[:0], None) == "joint"
    assert seen == ["separate_shared", ("fused", 20, 2, "topk"), ("fused", 20, 0, "empty")]


if __name__ == "__main__":
    generated = Path(sys.argv[1])
    check_routed_dispatch(generated)
    check_model_hook(generated)
    print(json.dumps({
        "routed_scale_once": True,
        "unchanged_router_weights": True,
        "inactive_dispatch_rows_masked": True,
        "draft_top3_padding": True,
        "shared_path_and_legacy_fallback": True,
        "empty_rank_keeps_fused_collective": True,
    }))
