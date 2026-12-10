"""Preserve the qualified 2048-row native QLI partition when attention uses TP8."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import subprocess


PATCHES = {
    "combined_qli/qli_query_parallel.py": (
        "b2fc1bcb5a6f44c338f1e8e3ca36c3acd48c60692782eee6e678cd988991929e",
        (
            ("and rows == 8192 and batch_size == 1 and max_query_len == rows",
             "and (attn_tp_size, rows) in ((4, 8192), (8, 16384))\n"
             "                and batch_size == 1 and max_query_len == rows"),
            ("and global_end >= rows and attn_tp_size == 4 and rows % 4 == 0",
             "and global_end >= rows"),
            ("plan_query_rows(rows, global_end, parallel.attn_tp_rank, 4, ratio)",
             "plan_query_rows(rows, global_end, parallel.attn_tp_rank, parallel.attn_tp_size, ratio)"),
            ("rows=%s group=attention_tp world=4 graph=False",
             "rows=%s group=attention_tp world=%s graph=False"),
            ("parallel.tp_rank, parallel.attn_tp_rank, rows)",
             "parallel.tp_rank, parallel.attn_tp_rank, rows, parallel.attn_tp_size)"),
        ),
    ),
    "combined_qli/qli_local_preparation.py": (
        "a9d10fa74597c99cc48ea4491af5d3d3307cad09b49d4e960cc30d33b6dc9940",
        (("assert plan.world==4 and plan.rows==2048 and plan.total_rows==8192",
          "assert (plan.world, plan.total_rows) in ((4, 8192), (8, 16384)) and plan.rows == 2048"),),
    ),
    "continuation_G76_original_binding_model_20261115/hc_row_shard.py": (
        "c58696ff9e2485765f0c03656f44b10c6f801fee9cda8b96c94ed7a16547dfae",
        (("assert p.attn_cp_size == 1 and p.attn_tp_size == 4 and p.attn_dp_size == 4",
          "assert p.attn_cp_size == 1 and (p.attn_tp_size, p.attn_dp_size) in ((4, 4), (8, 2))"),),
    ),
    "continuation_G95_replica_model_fix_20261115/candidate/deepseek_v4.py": (
        "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe",
        (('''            if self.n_local_heads not in (16, 64):
                raise ValueError("A3 exact-head profile is validated only at16/64 heads")
''', '''            if self.n_local_heads == 8 and self.attn_tp_size == 8:
                # Use the established zero-pad and output slice around the H16 kernel.
                return 16
            if self.n_local_heads not in (16, 64):
                raise ValueError("A3 exact-head profile is validated only at 16/64 physical heads")
'''),),
    ),
    "continuation_G95_replica_model_fix_20261115/candidate/deepseek_v4_dspark.py": (
        "f3bbaa08eb2070a91b5181554c64afb36afed281af0ea703f03cc2c906ea6f58",
        (
            ('''        if exact_npu_heads and self.n_local_heads not in (16, 64):
            raise ValueError("A3 exact-head draft profile is validated only at16/64 heads")
''', '''        pad_npu_heads = exact_npu_heads and self.n_local_heads == 8 and self.attn_tp_size == 8
        if exact_npu_heads and self.n_local_heads not in (16, 64) and not pad_npu_heads:
            raise ValueError("A3 exact-head draft profile is validated only at 16/64 physical heads")
        if pad_npu_heads and pool.uniform_fp8:
            raise ValueError("The TP8 padded draft profile requires the BF16 KV path")
'''),
            ('''        if (
            pool.uniform_fp8
            and not self.q_head_norm
''', '''        if pad_npu_heads:
            q_padded = hidden_states.new_zeros(hidden_states.shape[0], 16, self.head_dim)
            q_out = q_padded[:, :self.n_local_heads, :]
        elif (
            pool.uniform_fp8
            and not self.q_head_norm
'''),
            ('''        attn_sink = self._local_attn_sink(self.n_local_heads if exact_npu_heads else None)
''', '''        kernel_heads = 16 if pad_npu_heads else self.n_local_heads if exact_npu_heads else None
        attn_sink = self._local_attn_sink(kernel_heads)
'''),
        ),
    ),
    "owner-count-overlay/fuseep_dsv41.py": (
        "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30",
        (('''    if len(global_num_tokens) != 4 or any(not isinstance(n, int) or n < 0 for n in global_num_tokens):
        raise ValueError('Expected current four-DP CPU token counts')
''', '''    # DP2 and DP4 both bound each of the 16 EP senders by the maximum full DP row count.
    if len(global_num_tokens) not in (2, 4) or any(not isinstance(n, int) or n < 0 for n in global_num_tokens):
        raise ValueError('Expected current two- or four-DP CPU token counts')
'''),),
    ),
    "run_benchmark.py": (
        "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933",
        (
            ("item['rows']==8192", "item['rows']==16384"),
            ("actual full-span 8192-row QLI warmup parity not complete",
             "actual full-span 16384-row QLI warmup parity not complete"),
        ),
    ),
}
PLANNER = "4a6e73c7dc130636540941b3fa8159c8842971e8676b81c925e378d2767b5146"


def edit(raw, name):
    checksum, changes = PATCHES[name]
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Unexpected qualified QLI source: {name}")
    text = raw.decode()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected QLI source anchor: {before[:100]}")
        text = text.replace(before, after, 1)
    compile(text, name, "exec")
    return text


def validate_geometry(predicate_source, planner_source):
    # The pinned planner imports only dataclasses and does not initialize the runtime.
    plan = run_path(str(planner_source))["plan_query_rows"]
    tree = ast.parse(predicate_source)
    predicate = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == "eligible_query_partition")
    namespace = {}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), "<eligibility>", "exec"), namespace)
    eligible = namespace["eligible_query_partition"]
    common = dict(enabled=True, ordinary_prefill=True, graph_mode=False, batch_size=1,
                  attn_cp_size=1, cp_active=False, sp_active=False, has_tbo=False,
                  encoder_replay=False, contract_matches=True)
    for world, rows in ((4, 8192), (8, 16384)):
        case = dict(common, rows=rows, max_query_len=rows, global_end=2 * rows, attn_tp_size=world)
        assert eligible(**case)
        for key, value in (("batch_size", 2), ("graph_mode", True), ("cp_active", True),
                           ("attn_tp_size", 16), ("global_end", rows - 1)):
            assert not eligible(**{**case, key: value})
        for ratio in (1, 2):
            for global_end in (rows, 2 * rows + 1, 262144):
                parts = [plan(rows, global_end, rank, world, ratio) for rank in range(world)]
                assert all(p.rows == 2048 for p in parts)
                assert [(p.start, p.end) for p in parts] == [(j * 2048, (j + 1) * 2048) for j in range(world)]
                assert [p.causal_end for p in parts] == [global_end - rows + p.end for p in parts]


def validate_hc_layout(source):
    from dataclasses import dataclass

    tree = ast.parse(source)
    layout = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RowLayout")
    namespace = {"dataclass": dataclass}
    exec(compile(ast.Module(body=[layout], type_ignores=[]), "<HC row layout>", "exec"), namespace)
    rows_type = namespace["RowLayout"]
    for size in (4, 8):
        for rows in (0, 1, 7, 8, 9, 8192, 16384, 16387):
            pieces = [rows_type(rows, size, rank) for rank in range(size)]
            restored = [i for p in pieces for i in range(p.start, p.start + p.count)]
            assert restored == list(range(rows))
            assert all(p.count <= p.chunk for p in pieces)


def validate_attention_padding(source):
    from types import SimpleNamespace

    tree = ast.parse(source)
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_kernel_num_heads")
    namespace = {"_is_npu": True, "os": SimpleNamespace(environ={"SGLANG_V41_A3_EXACT_HEADS": "1"})}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "<A3 head profile>", "exec"), namespace)
    select = namespace["_kernel_num_heads"]
    for logical_heads, tp, physical_heads in ((8, 8, 16), (16, 4, 16), (64, 1, 64)):
        assert select(SimpleNamespace(n_local_heads=logical_heads, attn_tp_size=tp), 40) == physical_heads
    try:
        select(SimpleNamespace(n_local_heads=8, attn_tp_size=4), 40)
    except ValueError:
        return
    raise AssertionError("Unexpected unscoped H8 profile")


def validate_received_capacity(source):
    tree = ast.parse(source)
    method = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "received_capacity")
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "<FuseEP receive bound>", "exec"), namespace)
    capacity = namespace["received_capacity"]
    ceiling = 196608
    for metadata in ([16384, 0], [8192, 8192, 8192, 8192]):
        assert capacity(ceiling, 2048, 6, 16, metadata) == ceiling
    for metadata in ([40, 0], [40, 0, 0, 0]):
        assert capacity(ceiling, 20, 6, 16, metadata) == 40 * 16 * 6
    assert capacity(ceiling, 0, 6, 16, [0, 0]) == ceiling
    assert capacity(ceiling, 0, 6, 16, None) == ceiling
    for metadata in ([4, 4], [40], [40, -1], [40, 0, 0, 0, 0]):
        try:
            capacity(ceiling, 20, 6, 16, metadata)
        except ValueError:
            continue
        raise AssertionError(f"Unexpected malformed CPU token metadata: {metadata}")


def stage(job):
    job = job.resolve(strict=True)
    runtime = job / "runtime"
    planner = runtime / "combined_qli/qli_query_rows.py"
    if sha256(planner.read_bytes()).hexdigest() != PLANNER:
        raise ValueError("The production QLI row planner changed")
    bodies = {}
    paths = {}
    for name in PATCHES:
        path = job / name if name.startswith("owner-count-overlay/") else runtime / name
        if path.resolve(strict=True) != path:
            raise ValueError(f"The QLI source must be private to this stage: {name}")
        paths[name] = path
        bodies[name] = edit(path.read_bytes(), name)
    validate_geometry(bodies["combined_qli/qli_query_parallel.py"], planner)
    validate_hc_layout(bodies["continuation_G76_original_binding_model_20261115/hc_row_shard.py"])
    validate_attention_padding(bodies["continuation_G95_replica_model_fix_20261115/candidate/deepseek_v4.py"])
    validate_received_capacity(bodies["owner-count-overlay/fuseep_dsv41.py"])
    manifest = job / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    selected = {}
    for name, text in bodies.items():
        path = paths[name]
        written = text.encode()
        path.write_bytes(written)
        entries[path.relative_to(job).as_posix()] = sha256(written).hexdigest()
        selected[name] = sha256(written).hexdigest()
    manifest.write_text("".join(f"{entries[path]}  {path}\n" for path in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=job, check=True)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    print(json.dumps(stage(parser.parse_args().candidate), indent=2))
