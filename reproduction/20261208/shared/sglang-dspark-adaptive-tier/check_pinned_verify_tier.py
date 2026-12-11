"""Run the pinned SGLang planner's compact tier logic without model execution."""

import argparse
import ast
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


PLANNER_SHA = "cedbe99d97758e7520dc99c0ff0ae4b797ce6e1eb10455f4aeeea346ee675052"


def check(source):
    assert sha256(source).hexdigest() == PLANNER_SHA
    tree = ast.parse(source)
    wanted = {"_resolve_verify_tier", "verify_layout_graph_num_tokens_floor", "ragged_capture_num_tokens",
              "ragged_capture_max_slots", "ragged_layout_exceeds_captured_grid", "dp_global_verify_tier_num_tokens"}
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in functions} == wanted
    for node in functions:
        node.decorator_list = []
    compact = object()
    ns = SimpleNamespace
    scope = {"RaggedVerifyMode": ns(COMPACT=compact), "VerifyTierResolution": ns,
             "round_up_grid": lambda floor, grid: grid[bisect_left(grid, floor)]}
    exec("from __future__ import annotations\n" + "\n".join(ast.unparse(node) for node in functions), scope)
    runner = ns(decode_cuda_graph_runner=ns(ragged_verify_mode=True, max_bs=4, capture_num_tokens=list(range(1, 21))))
    planner = ns(_dynamic_graph_tier=False, _ragged_verify_mode=compact, verify_num_draft_tokens=5, model_runner=runner)
    values = []
    for local_budget in (4, 8, 12, 20):
        pinned = scope["_resolve_verify_tier"](planner, num_reqs=4, global_num_reqs=4,
                                               dp_tier_num_tokens=None, budget=local_budget)
        coordinated = scope["_resolve_verify_tier"](planner, num_reqs=4, global_num_reqs=4,
                                                    dp_tier_num_tokens=local_budget, budget=local_budget)
        assert pinned.graph_num_tokens_floor == 20 and pinned.graph_num_tokens == 20
        assert coordinated.graph_num_tokens_floor == local_budget
        values.append({"local_budget": local_budget, "pinned_token_floor": pinned.graph_num_tokens_floor,
                       "externally_agreed_token_floor": coordinated.graph_num_tokens_floor})
    choose_global = scope["dp_global_verify_tier_num_tokens"]
    logical_dp_tiers = [4, 8, 12, 0]
    replicated_rank_tiers = [tier for tier in logical_dp_tiers for _ in range(4)]
    assert choose_global(global_tier_num_tokens=replicated_rank_tiers) == choose_global(
        global_tier_num_tokens=logical_dp_tiers) == 12
    assert choose_global(global_tier_num_tokens=[4, 8, 12, -1]) is None
    return {"scope": "Extracted native planner and floor helpers, hypothetical in-memory graph grid and four requests by five verify rows. No graph capture or model benchmark.",
            "planner_sha256": PLANNER_SHA, "examples": values,
            "replicated_four_tp_values_example_global_tier": 12,
            "unknown_rank_budget_keeps_pinned_fallback": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("planner", type=Path)
    print(json.dumps(check(parser.parse_args().planner.read_bytes()), indent=2))
