"""Exercise the real width guards without a server or accelerator."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from wide48_guardrails import BENCH, CALLER, READY, WARM, render_checks


def execute(nodes, namespace):
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<validation fixture>","exec"),namespace)
    return namespace


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root):
    expected = 12288
    rendered = render_checks(root,expected,digest)
    stage = {
        "tp_size":16,"ep_size":16,"attn_dp_size":4,"chunked_prefill_size":expected,
        "max_running_requests":16,"speculative_dspark_block_size":4,"kv_cache_dtype":"bfloat16",
        "speculative_num_draft_tokens":5,"speculative_algorithm":"DSPARK",
        "moe_a2a_backend":"ascend_fuseep","ep_num_redundant_experts":16,"enable_eplb":False,
        "engram_config":{"placement":"cpu","replication":"per_node","lookup":"all_reduce"},
    }

    ready_nodes = [item for item in ast.parse(rendered[READY]).body
                   if isinstance(item,ast.FunctionDef) and item.name in ("expect","check_sglang")]
    check_ready = execute(ready_nodes,{})["check_sglang"]
    nodes = ast.parse(rendered[BENCH])
    gate, = (e for e in ast.walk(nodes) if isinstance(e,ast.FunctionDef) and e.name=="sg_gate")
    preamble = []
    for item in gate.body:
        if isinstance(item,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="s" for t in item.targets):
            break
        preamble.append(item)
    assert len(preamble)==6
    gate.body = preamble

    def check_bench(info):
        entry = execute([gate],{"json":json,"api":lambda _:json.dumps(info).encode(),"engine":"sglang"})
        entry["sg_gate"]()

    def must_reject(fn,value):
        try:
            fn(value)
        except AssertionError:
            return
        raise AssertionError("Validation unexpectedly accepted the wrong contract")

    for guard in (check_ready,check_bench):
        guard(stage)
        must_reject(guard,{**stage,"chunked_prefill_size":8192})
        must_reject(guard,{**stage,"attn_dp_size":2})
    must_reject(check_ready,{**stage,"kv_cache_dtype":"auto"})
    must_reject(check_bench,{**stage,"moe_a2a_backend":"none"})
    # Recover the independent formal transition assert from the source.
    parity, = (node for node in ast.walk(nodes) if isinstance(node,ast.Assert)
               and isinstance(node.msg,ast.Constant) and "QLI warmup parity" in str(node.msg.value))

    def check_parity(rows,exact=True):
        qli_checks=[{"ratios":{"2":{"indices_exact":exact,"lengths_checked":True,"rows":rows}}} for _ in range(16)]
        execute([parity],{"qli_checks":qli_checks})

    check_parity(expected)
    for rows,exact in ((8192,True),(expected,False)):
        try:
            check_parity(rows,exact)
        except AssertionError:
            pass
        else:
            raise AssertionError("Parity guard accepted invalid receipts")

    warm, = (node for node in ast.parse(rendered[WARM]).body
             if isinstance(node,ast.FunctionDef) and node.name=="needs_check")
    ns = execute([warm],{"os":SimpleNamespace(environ={"SGLANG_TASK18_WIDE_PREFILL_48K":"1"}),
                         "DIRECTORY":"fixture","_VERIFIED":{}})
    assert not ns["needs_check"](2,8192) and ns["needs_check"](2,12288)
    ns["_VERIFIED"][2] = {"rows":12288}
    assert not ns["needs_check"](2,12288)
    assert "needs_check(compress_ratio, query.shape[0])" in rendered[CALLER]
    return {"scope":"Actual live readiness, AISBench configuration and QLI guard sources executed in CPU fixtures.",
            "expected_rows":expected,"readiness_and_aisbench_preflight_agree":True,
            "warmup_qli_gates_only_on_actual_wide_rows":True,
            "formal_transition_requires_wide_indices_and_lengths_parity":True,
            "unchanged_layout_dtype_and_backend_checks_reject_mismatches":True,
            "source_sha256":{path.as_posix():sha256(code.encode()).hexdigest() for path,code in rendered.items()}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    print(json.dumps(verify(p.parse_args().source.resolve()),indent=2))
