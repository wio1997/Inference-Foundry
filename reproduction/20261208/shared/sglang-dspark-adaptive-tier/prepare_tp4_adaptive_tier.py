"""Expose the existing cross-DP verify-tier gather to a TP4 trial."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from check_pinned_verify_tier import PLANNER_SHA


OPTION = "SGLANG_TASK18_DSPARK_TP4_VERIFY_TIER"


def render(source):
    if sha256(source).hexdigest() != PLANNER_SHA:
        raise ValueError("Unexpected native DSpark planner source")
    text = source.decode()
    gate = "                and get_parallel().attn_tp_size == 1\n"
    assert text.count(gate) == 1
    text = text.replace("import logging\n", "import logging\nimport os\n", 1)
    text = text.replace(gate, f'''                and (
                    get_parallel().attn_tp_size == 1
                    or (get_parallel().attn_tp_size == 4 and os.environ.get("{OPTION}") == "1")
                )
''', 1)
    compile(text, "dspark_planner.py", "exec")
    return text


def condition_source(text):
    candidates = [node.value for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == "_dp_tier_gather_enabled"
                          for target in node.targets) and isinstance(node.value, ast.BoolOp)]
    value, = candidates
    return compile(ast.Expression(value), "<dp-tier-condition>", "eval")


def check(old_text, new_text):
    old, new = (condition_source(text) for text in (old_text, new_text))
    ns = SimpleNamespace
    compact, static = object(), object()
    cp, pp, dp_attention, disaggregation = 1, 1, True, "null"
    tp, overlap, mode, skip_all_gather, mlp_gather = 1, True, compact, False, True
    enabled = {OPTION: "1"}
    world = {
        "self": ns(), "RaggedVerifyMode": ns(COMPACT=compact),
        "os": ns(environ={}),
        "is_dp_attention_enabled": lambda: dp_attention,
        "require_mlp_tp_gather": lambda: mlp_gather,
        "get_parallel": lambda: ns(attn_tp_size=tp, attn_cp_size=cp, pp_size=pp),
        "get_schedule": lambda: ns(disable_overlap_schedule=not overlap),
        "get_disagg": lambda: ns(disaggregation_mode=disaggregation),
        "envs": ns(SGLANG_SCHEDULER_SKIP_ALL_GATHER=ns(get=lambda: skip_all_gather)),
    }
    checked = 0
    for tp in (1, 2, 4, 8):
        for cp, pp, dp_attention, disaggregation, overlap, mode, skip_all_gather, mlp_gather in (
            (1, 1, True, "null", True, compact, False, True),
            (2, 1, True, "null", True, compact, False, True),
            (1, 2, True, "null", True, compact, False, True),
            (1, 1, False, "null", True, compact, False, True),
            (1, 1, True, "decode", True, compact, False, True),
            (1, 1, True, "null", False, compact, False, True),
            (1, 1, True, "null", True, static, False, True),
            (1, 1, True, "null", True, compact, True, True),
            (1, 1, True, "null", True, compact, False, False),
        ):
            world["self"]._ragged_verify_mode = mode
            world["os"].environ = {}
            before = eval(old, world)
            assert eval(new, world) == before
            world["os"].environ = enabled
            all_other_guards = (cp == pp == 1 and dp_attention and disaggregation == "null"
                                and overlap and mode is compact and not skip_all_gather and mlp_gather)
            assert eval(new, world) == ((tp == 1 or tp == 4) and all_other_guards)
            checked += 2
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("planner", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.planner.read_bytes()
    patched = render(source)
    verified = check(source.decode(), patched)
    args.output.write_text(patched)
    print(json.dumps({"scope": "Pinned source rendering and CPU checks of graph-tier eligibility. Actual TP4 collective scheduling, graph replay and throughput are pending.",
                      "source_sha256": PLANNER_SHA, "candidate_sha256": sha256(patched.encode()).hexdigest(),
                      "eligibility_cases_checked": verified, "option": OPTION}, indent=2))
