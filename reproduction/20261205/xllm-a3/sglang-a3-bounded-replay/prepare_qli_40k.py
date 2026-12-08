"""Bind Prefill QLI parity to the actual full chunk on Ascend DP4."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


BENCHMARK_SOURCE_SHA256 = {
    6144: "9fc59457ee498289617834c609c9d134fe5e3fe77bd399c62f39267e2a04d682",
    10240: "de7604fb00f38e7418f4ff710edcc033978f6f4d5bfd4fa5c7ab5f261cad193d",
}
PATCHES = {
    "combined_qli/qli_query_parallel.py": (
        "b2fc1bcb5a6f44c338f1e8e3ca36c3acd48c60692782eee6e678cd988991929e",
        (("and rows == 8192 and batch_size",
          "and rows in (8192, WARM_PARITY_ROWS) and batch_size"),
         ("_LOGGED = set()",
          "_LOGGED = set()\nWARM_PARITY_ROWS = int(os.environ.get('SGLANG_QLI_LOCAL_WARM_ROWS', '8192'))\n"
          "assert WARM_PARITY_ROWS in (8192, 10240)")),
    ),
    "combined_qli/qli_local_preparation.py": (
        "a9d10fa74597c99cc48ea4491af5d3d3307cad09b49d4e960cc30d33b6dc9940",
        (("assert plan.world==4 and plan.rows==2048 and plan.total_rows==8192",
          "assert plan.world == 4 and plan.total_rows in (8192, 10240)\n"
          "    assert plan.rows * plan.world == plan.total_rows"),),
    ),
    "combined_qli/qli_warm_validation.py": (
        "b35b2d19c421dbd5e78f7d29d0310d7e1d03074c0649f4e413353c90689a11d9",
        (("_VERIFIED={}",
          "_VERIFIED={}\n_ROWS = int(os.environ.get('SGLANG_QLI_LOCAL_WARM_ROWS', '8192'))\n"
          "assert _ROWS in (8192, 10240)"),
         ("def needs_check(ratio):\n    return bool(DIRECTORY and ratio not in _VERIFIED)",
          "def needs_check(ratio, rows):\n    return bool(DIRECTORY and rows == _ROWS and ratio not in _VERIFIED)"),
         ("    assert rank in range(16)",
          "    assert rank in range(16) and new_indices.shape[0] == old_indices.shape[0] == _ROWS")),
    ),
    "combined_qli/a3_source_components.py": (
        "1ffacc57139fa2ac36380a427d07d04bafd0ca37f853f1896c0072b80ec5c486",
        (("qli_warm_validation.needs_check(compress_ratio)",
          "qli_warm_validation.needs_check(compress_ratio, selected.shape[0])"),),
    ),
    "run_benchmark.py": (
        "de7604fb00f38e7418f4ff710edcc033978f6f4d5bfd4fa5c7ab5f261cad193d",
        (("item['rows']==8192", "item['rows']==10240"),
         ("actual full-span 8192-row QLI warmup parity not complete",
          "actual full-span 10240-row QLI warmup parity not complete")),
    ),
}


def check_geometry(source, row_planner, chunk_rows):
    def function(code, name):
        tree = ast.parse(code)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.Module(body=[node], type_ignores=[])

    plan_namespace = {}
    # Reuse the unchanged production row planner, which has only CPU geometry.
    exec(compile(row_planner, "<pinned QLI row planner>", "exec"), plan_namespace)
    plan = plan_namespace["plan_query_rows"]
    tree = function(source, "eligible_query_partition")
    for expected in (8192, chunk_rows):
        env = {"WARM_PARITY_ROWS": expected}
        exec(compile(tree, "<QLI prefill eligibility>", "exec"), env)
        eligible = env["eligible_query_partition"]
        for rows in (8192, chunk_rows):
            config = dict(enabled=True, ordinary_prefill=True, graph_mode=False,
                          rows=rows, batch_size=1, max_query_len=rows, global_end=262144,
                          attn_tp_size=4, attn_cp_size=1, cp_active=False, sp_active=False,
                          has_tbo=False, encoder_replay=False, contract_matches=True)
            assert eligible(**config) == (rows == 8192 or expected == chunk_rows)
            assert not eligible(**{**config, "batch_size": 2})
            assert not eligible(**{**config, "graph_mode": True})
            assert not eligible(**{**config, "cp_active": True})
            assert not eligible(**{**config, "global_end": rows - 1})
            assert not eligible(**{**config, "rows": rows - 128, "max_query_len": rows - 128})
            for ratio in (1, 2):
                for global_end in (rows, 2 * rows, 32768, 262144):
                    partitions = [plan(rows, global_end, rank, world=4, ratio=ratio) for rank in range(4)]
                    assert [(p.start, p.end, p.causal_end) for p in partitions] == [
                        (rank * rows // 4, (rank + 1) * rows // 4,
                         global_end - rows + (rank + 1) * rows // 4) for rank in range(4)
                    ]


def prepare(runtime, chunk_rows=10240):
    benchmark_sha = BENCHMARK_SOURCE_SHA256[chunk_rows]
    changes = {}
    for path, (expected, replacements) in PATCHES.items():
        if path == "run_benchmark.py":
            expected = benchmark_sha
        data = (runtime / path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected source for {path}")
        code = data.decode()
        for old, new in replacements:
            if code.count(old) != 1:
                raise ValueError(f"Unexpected source context for {path}")
            code = code.replace(old, new.replace("10240", str(chunk_rows)))
        compile(code, path, "exec")
        changes[path] = code

    row_planner = (runtime / "combined_qli/qli_query_rows.py").read_bytes()
    if sha256(row_planner).hexdigest() != "4a6e73c7dc130636540941b3fa8159c8842971e8676b81c925e378d2767b5146":
        raise ValueError("Unexpected QLI row planner")
    check_geometry(changes["combined_qli/qli_query_parallel.py"], row_planner, chunk_rows)
    for path, code in changes.items():
        (runtime / path).write_text(code)
    return {path: sha256(code.encode()).hexdigest() for path, code in changes.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--rows", type=int, choices=tuple(BENCHMARK_SOURCE_SHA256), default=10240)
    args = parser.parse_args()
    print(json.dumps(prepare(args.runtime, args.rows), indent=2))
