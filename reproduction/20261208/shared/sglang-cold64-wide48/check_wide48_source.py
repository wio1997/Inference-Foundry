"""Check the rendered source's width and collective-selection boundaries."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from stage_cold64_wide48 import render


def function(text, name, **globals_):
    definition, = (node for node in ast.parse(text).body
                   if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(globals_)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "<rendered source>", "exec"), scope)
    return scope[name]


def verify(source):
    programs = render(source)
    shard, = (value for path, value in programs.items() if path.name == "smla_query_parallel.py")
    qli, = (value for path, value in programs.items() if path.name == "qli_query_parallel.py")
    expert, = (value for path, value in programs.items() if path.name == "fuseep_dsv41.py")
    choices = function(expert, "_wide_dispatch_shape")
    assert choices((18464, 12336, 6160, 0), 196608, 32768) == (18464,)
    assert choices((50677, 33784, 16893, 0), 196608, 32768) == (33784, 16893)
    assert choices((294912, 196608, 98304, 0), 196608, 32768) == (196608, 98304)
    for invalid in ((10, 5, 5, 1), (300000, 200000, 100000, 0)):
        try:
            choices(invalid, 196608, 32768)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid geometry reached a dispatch")
    common = {"enabled":True,"ordinary":True,"graph":False,"batch":1,"end":61440,
              "tp":4,"cp":1,"cp_active":False,"sp_active":False,"tbo":False,"replay":False,
              "target":True,"heads":16,"dim":512,"topk":512,"ori_mask":4,"left":127,"right":0,"explicit_ori":False}
    old, wide = (function(shard,"eligible",WIDE_ENABLED=enabled) for enabled in (False,True))
    assert old(**common,rows=8192,max_q=8192) and not old(**common,rows=12288,max_q=12288)
    assert wide(**common,rows=12288,max_q=12288) and wide(**common,rows=4096,max_q=4096)
    assert not wide(**{**common,"graph":True},rows=12288,max_q=12288)
    qli_opts = {"enabled":True,"ordinary_prefill":True,"graph_mode":False,"batch_size":1,
                "global_end":61440,"attn_tp_size":4,"attn_cp_size":1,"cp_active":False,
                "sp_active":False,"has_tbo":False,"encoder_replay":False,"contract_matches":True}
    old, wide = (function(qli,"eligible_query_partition",WIDE_ENABLED=enabled) for enabled in (False,True))
    assert old(**qli_opts,rows=8192,max_query_len=8192) and not old(**qli_opts,rows=12288,max_query_len=12288)
    assert wide(**qli_opts,rows=12288,max_query_len=12288) and not wide(**qli_opts,rows=4096,max_query_len=4096)
    assert not wide(**{**qli_opts,"graph_mode":True},rows=12288,max_query_len=12288)
    return {"scope":"CPU execution of rendered predicates and dispatch choice, plus compilation of six pinned sources.",
            "compiled":{name.as_posix():sha256(program.encode()).hexdigest() for name,program in programs.items()},
            "capacity_shapes":["18464 whole","50677 split","294912 split"],
            "invalid_routes_and_over_capacity_rejected":True,
            "smla_tested_widths":[4096,8192,12288],"qli_tested_widths":[8192,12288],
            "non_default_widths_require_opt_in":True,"graph_fast_path_excluded":True}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    print(json.dumps(verify(p.parse_args().source.resolve(strict=True)),indent=2))
