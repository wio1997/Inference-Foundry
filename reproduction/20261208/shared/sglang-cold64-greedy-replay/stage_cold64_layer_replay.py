"""Stage layer sampling on the validated target-only cold-64K deployment."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

PINS = {
    "inputs.sha256": "3cba0ff1fc0794d415271a723bf574e845f06c87e23a504ac600bd0d51dce796",
    "launch.sh": "c541447b0427db2807757adab41feb86ade131890cb03baaacc8f8059cba7ac2",
    "fixed-answer-65536.json": "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057",
    "run_sglang_a3_tail_formal.sh": "fba3d7b1430c506615578ed4d6322ceab0c0e59f47a935b8fc7e460a5135d40e",
}
MODEL = "446a7bde07f90ae27690c023ff83d3d1cfe897b73fb7a2d463dcbb6b9eb38c63"
HC_ROW = "c58696ff9e2485765f0c03656f44b10c6f801fee9cda8b96c94ed7a16547dfae"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
OBSERVER = "layer_replay_observer.py"
WORKLOAD = "run_layer_replay_workload.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind(path, sublayers=False, attention=False, aligned_attention=False, row_reduce_scatter=False,
         aicpu_row_group=False):
    assert digest(path) == MODEL
    text = path.read_text()
    tree = ast.parse(text)
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Model")
    method, = (node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name == "_forward_layers_hc_pre_from_prev")
    lines = text.splitlines(keepends=True)
    begin, end = method.lineno - 1, method.end_lineno
    for node in sorted((n for n in ast.walk(method) if isinstance(n, ast.Return)),
                       key=lambda n: -n.lineno):
        pad = " " * node.col_offset
        lines.insert(node.lineno - 1, pad + "if layer_probe is not None:\n" +
                     pad + "    layer_probe.state('return', self.end_layer, state)\n" +
                     pad + "    layer_probe.finish()\n")
        end += 1
    block = "".join(lines[begin:end])
    start = "        state = mhc.HcState(hidden_states)\n"
    loop = "        for i in range(self.start_layer, self.end_layer):\n"
    assert block.count(start) == block.count(loop) == 1
    block = block.replace(start, start + """        from layer_replay_observer import Observer
        layer_probe = None
        if not get_is_capture_mode() and not is_in_breakable_cuda_graph():
            layer_probe = Observer.begin(forward_batch)
        if layer_probe is not None:
            layer_probe.tensor('entry', -1, 'embedding', hidden_states)
""", 1)
    block = block.replace(loop, loop + """            if layer_probe is not None:
                layer_probe.state('layer_input', i, state)
""", 1)
    if sublayers:
        anchor = "                state = state.take_rows(tail.rows)\n"
        assert block.count(anchor) == 1
        block = block.replace(anchor, anchor + """                if layer_probe is not None:
                    layer_probe.state('after_tail_slice', i, state)
""", 1)
        scope = "                            with moe_scope:\n"
        assert block.count(scope) == 1
        native = "                                moe_scope = replay_tail_mega_moe(late_dp_counts, hc_rows.size)\n"
        assert block.count(native) == 1
        block = block.replace(native, native + """                                if layer_probe is not None:
                                    layer_probe.native_moe_layers.append(i)
""", 1)
        block = block.replace(scope, """                            tap_scope = layer_probe.sublayer(i) if layer_probe is not None else nullcontext()
                            with moe_scope, tap_scope:
""", 1)
    result = "".join(lines[:begin]) + block + "".join(lines[end:])
    if attention:
        result = bind_attention(result, aligned=aligned_attention)
    if row_reduce_scatter:
        result = bind_wo_b_partial(result)
    if aicpu_row_group:
        result = bind_row_group_initialization(result)
    compile(result, path.name, "exec")
    return result


def bind_attention(text, aligned=False):
    tree = ast.parse(text)
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MQALayer")
    rows = 128 if aligned else 1
    methods = {
        "_forward_prepare": (
            ("        x_linear = x_quant if x_quant is not None else x\n",
             "        from layer_replay_observer import attention_tensor\n"
             f"        attention_tensor('attn_projection_input', x_linear, rows={rows})\n"),
            ("            kv_for_cache = kv\n",
             "            attention_tensor('attn_cache_write_input', kv, rows=128)\n"),
        ),
        "forward": (
            ("        attn_k = kv if kv is not None else q\n",
             "        from layer_replay_observer import attention_tensor\n"),
            ("            save_kv_cache = False\n",
             f"            attention_tensor('attn_query', attn_q, rows={rows})\n"),
            ("        o = self._project_wo_a(\n",
             f"        attention_tensor('attn_backend_output', o, rows={rows})\n", "before"),
            ("        return self._project_wo_b(o, defer_all_reduce)\n",
             f"        attention_tensor('attn_wo_a_output', o, rows={rows})\n", "before_last"),
        ),
        "_project_wo_b": (
            ("        if defer_all_reduce:\n",
             "        from layer_replay_observer import attention_tensor\n"
             f"        attention_tensor('attn_wo_b_output', o, rows={rows})\n", "before"),
        ),
    }
    if aligned:
        methods["_project_wo_b"] += (
            ("            o = attn_tp_all_reduce(o)\n",
             "            attention_tensor('attn_after_tp_reduce', o, rows=128)\n"),
        )
    lines = text.splitlines(keepends=True)
    for node in reversed(cls.body):
        if not isinstance(node, ast.FunctionDef) or node.name not in methods:
            continue
        start, stop = node.lineno - 1, node.end_lineno
        method = "".join(lines[start:stop])
        for old, addition, *mode in methods.pop(node.name):
            if mode == ["before_last"]:
                head, exact, tail = method.rpartition("\n" + old)
                assert exact and not tail
                method = head + "\n" + addition + old
                continue
            assert method.count(old) == 1, (node.name, old)
            replacement = addition + old if mode else old + addition
            method = method.replace(old, replacement, 1)
        lines[start:stop] = method.splitlines(keepends=True)
    assert not methods
    return "".join(lines)


def bind_wo_b_partial(text):
    cls, = (node for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef) and node.name == "MQALayer")
    keyword = "return_wo_b_partial"
    edits = {
        "_forward_real_rows": (
            ("        defer_all_reduce: bool,\n", f"        defer_all_reduce: bool,\n        {keyword}: bool,\n"),
            ("                defer_all_reduce=defer_all_reduce,\n",
             f"                defer_all_reduce=defer_all_reduce,\n                {keyword}={keyword},\n"),
        ),
        "forward": (
            ("        defer_all_reduce: bool = False,\n",
             f"        defer_all_reduce: bool = False,\n        *,\n        {keyword}: bool = False,\n"),
            ("                defer_all_reduce=defer_all_reduce,\n",
             f"                defer_all_reduce=defer_all_reduce,\n                {keyword}={keyword},\n"),
            ("self._project_wo_b(o, defer_all_reduce)",
             f"self._project_wo_b(o, defer_all_reduce, {keyword}={keyword})", 2),
        ),
        "_project_wo_b": (
            ("def _project_wo_b(self, o, defer_all_reduce: bool = False):",
             f"def _project_wo_b(self, o, defer_all_reduce: bool = False, *, {keyword}: bool = False):"),
            ("        defer_all_reduce = defer_all_reduce and (",
             f"        if {keyword}:\n"
             "            assert _is_npu and not defer_all_reduce and not self.wo_b.reduce_results\n"
             "            assert 1 < self.attn_tp_size < get_parallel().tp_size\n"
             "        defer_all_reduce = defer_all_reduce and ("),
            ("            skip_all_reduce=defer_all_reduce,",
             f"            skip_all_reduce=defer_all_reduce or {keyword},"),
            ("        if defer_all_reduce:\n", f"        if defer_all_reduce or {keyword}:\n"),
        ),
    }
    lines = text.splitlines(keepends=True)
    for node in reversed(cls.body):
        if not isinstance(node, ast.FunctionDef) or node.name not in edits:
            continue
        start, stop = node.lineno - 1, node.end_lineno
        method = "".join(lines[start:stop])
        for old, new, *count in edits.pop(node.name):
            assert method.count(old) == (count[0] if count else 1), (node.name, old)
            method = method.replace(old, new)
        lines[start:stop] = method.splitlines(keepends=True)
    assert not edits
    return "".join(lines)


def bind_row_group_initialization(text):
    cls, = (node for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Model")
    constructor, = (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    lines = text.splitlines(keepends=True)
    start, stop = constructor.lineno - 1, constructor.end_lineno
    source = "".join(lines[start:stop])
    anchor = "        super().__init__()\n"
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + """        from hc_row_shard import init_aicpu_row_group
        init_aicpu_row_group()
""", 1)
    return "".join(lines[:start]) + source + "".join(lines[stop:])


def bind_hc_row(path, aligned_attention=False, row_reduce_scatter=False, aicpu_row_group=False,
                aicpu_row_all_reduce=False):
    assert digest(path) == HC_ROW
    text = path.read_text()
    edits = (
        ("    from sglang.srt.models.deepseek_common.moe_transport import MoeRowTransport\n",
         "    from layer_replay_observer import sublayer_state, sublayer_tensor\n"),
        ("    x = layout.gather(mhc.combine(layer.attn_hc, state))\n", "    sublayer_tensor('attention_input', x)\n"),
        ("    y_local = layout.shard(y)\n", "    sublayer_tensor('attention_output', y_local)\n"),
        ("    del residual, y_local\n", "    sublayer_state('attention_post', state)\n"),
        ("    x = mhc.combine(layer.ffn_hc, state)\n", "    sublayer_tensor('moe_input', x)\n"),
        ("    y = prepared.return_output(y)\n", "    sublayer_tensor('moe_output', y)\n"),
    )
    for old, addition in edits:
        assert text.count(old) == 1
        text = text.replace(old, old + addition, 1)
    if aligned_attention:
        old = "    y_local = layout.shard(y)\n"
        assert text.count(old) == 1
        text = text.replace(old,
                            "    from layer_replay_observer import attention_tensor\n"
                            "    attention_tensor('attn_before_hc_row_shard', y, rows=128)\n" + old,
                            1)
    if row_reduce_scatter or aicpu_row_all_reduce:
        text = bind_hc_reduce_scatter(text)
    if aicpu_row_group:
        text = bind_aicpu_row_group(text, all_reduce=aicpu_row_all_reduce)
    old = "    return mhc.run_moe_post("
    assert text.count(old) == 1
    text = text.replace(old, "    completed = mhc.run_moe_post(", 1)
    method = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "forward_layer")
    lines = text.splitlines(keepends=True)
    lines.insert(method.end_lineno, "    sublayer_state('moe_post', completed)\n    return completed\n")
    result = "".join(lines)
    compile(result, path.name, "exec")
    return result


def bind_aicpu_row_group(text, all_reduce=False, diagnostics=True):
    anchor = "from dataclasses import dataclass\n"
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + "import torch.distributed as dist\n", 1)
    anchor = "_LOGGED = set()\n"
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + """
_AICPU_ROW_GROUP = None


def init_aicpu_row_group():
    from sglang.srt.runtime_context import get_parallel
    import torch_npu

    global _AICPU_ROW_GROUP
    if _AICPU_ROW_GROUP is not None:
        return
    assert os.environ.get("HCCL_OP_EXPANSION_MODE") == "AIV"
    assert not os.environ.get("HCCL_DETERMINISTIC")
    parallel = get_parallel()
    assert dist.get_world_size() == parallel.tp_size == 16
    assert parallel.attn_tp_size == 4 and parallel.attn_dp_size == 4
    rank = dist.get_rank()
    start = rank // 4 * 4
    assert list(parallel.attn_tp_group.ranks) == list(range(start, start + 4))
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    # CANN in this deployment uses 2 for AI_CPU expansion.
    options.hccl_config = {"hccl_op_expansion_mode": 2, "hccl_buffer_size": 64}
    for first in range(0, 16, 4):
        ranks = list(range(first, first + 4))
        group = dist.new_group(ranks, backend="hccl", pg_options=options)
        if rank in ranks:
            _AICPU_ROW_GROUP = group
    assert _AICPU_ROW_GROUP is not None
    logging.getLogger(__name__).warning(
        'TASK18_HC_AICPU_ROW_GROUP rank=%s start=%s buffer_mib=64', rank, start,
    )
""", 1)
    old = "    from sglang.srt.layers.dp_attention import attn_tp_reduce_scatter_tensor\n"
    assert text.count(old) == 1
    text = text.replace(old, "", 1)
    if all_reduce:
        old = ("        y_local = torch.empty_like(y.partial[:layout.chunk])\n"
               "        attn_tp_reduce_scatter_tensor(y_local, y.partial.contiguous())\n")
        reduction = """        assert _AICPU_ROW_GROUP is not None
        dist.all_reduce(y.partial, group=_AICPU_ROW_GROUP)
"""
        if diagnostics:
            old += "        attention_tensor('attn_row_reduce_scatter', y_local, rows=layout.chunk)\n"
            reduction += """        attention_tensor('attn_after_tp_reduce', y.partial, rows=128)
        attention_tensor('attn_before_hc_row_shard', y.partial, rows=128)
"""
        assert text.count(old) == 1
        text = text.replace(old, reduction + "        y_local = layout.shard(y.partial)\n", 1)
        return text.replace("TASK18_ATTN_ROW_REDUCE_SCATTER", "TASK18_ATTN_SCOPED_AICPU_ALL_REDUCE")
    old = "        attn_tp_reduce_scatter_tensor(y_local, y.partial.contiguous())\n"
    assert text.count(old) == 1
    return text.replace(old, """        assert _AICPU_ROW_GROUP is not None
        dist.reduce_scatter_tensor(y_local, y.partial.contiguous(), group=_AICPU_ROW_GROUP)
""", 1)


def bind_hc_reduce_scatter(text, diagnostics=True):
    begin = "    with layer.self_attn.maybe_use_decode_attn_tp(forward_batch):\n"
    end = "    sublayer_tensor('attention_output', y_local)\n" if diagnostics else "    del y\n"
    assert text.count(begin) == text.count(end) == 1
    start, stop = text.index(begin), text.index(end)
    body = """    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import attn_tp_reduce_scatter_tensor
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from layer_replay_observer import attention_tensor

    # Each attention TP rank consumes its own contiguous HC row slice.
    scatter = (
        layout.rows > 0
        and layout.count == layout.chunk
        and layout.rows == layout.chunk * layout.size
        and not layer.self_attn.wo_b.reduce_results
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and forward_batch.forward_mode.is_extend_without_speculative()
        and getattr(get_attn_backend(), '_a3_tail_active', False)
    )
    with layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
        y = layer.self_attn(
            x=x, positions=positions, forward_batch=forward_batch,
            x_quant=None, defer_all_reduce=False, return_wo_b_partial=scatter,
        )
    del x
    if scatter:
        assert isinstance(y, mhc.AttnOutput) and y.partial.shape[0] == layout.rows
        y_local = torch.empty_like(y.partial[:layout.chunk])
        attn_tp_reduce_scatter_tensor(y_local, y.partial.contiguous())
        attention_tensor('attn_row_reduce_scatter', y_local, rows=layout.chunk)
    else:
        assert isinstance(y, torch.Tensor) and y.shape[0] == layout.rows
        attention_tensor('attn_before_hc_row_shard', y, rows=128)
        y_local = layout.shard(y)
"""
    if not diagnostics:
        body = body.replace("    from layer_replay_observer import attention_tensor\n", "")
        body = body.replace(
            "        attention_tensor('attn_row_reduce_scatter', y_local, rows=layout.chunk)\n",
            "        global _ROW_REDUCE_SCATTER_CALLS\n"
            "        _ROW_REDUCE_SCATTER_CALLS += 1\n"
            "        if _ROW_REDUCE_SCATTER_CALLS % 32 == 1:\n"
            "            from time import time_ns\n"
            "            from sglang.srt.runtime_context import get_parallel\n"
            "            logging.getLogger(__name__).warning(\n"
            "                'TASK18_ATTN_ROW_REDUCE_SCATTER rank=%s layer=%s calls=%s rows=%s wall_ns=%s',\n"
            "                get_parallel().tp_rank, layer.layer_id, _ROW_REDUCE_SCATTER_CALLS, layout.rows, time_ns(),\n"
            "            )\n",
        )
        body = body.replace("        attention_tensor('attn_before_hc_row_shard', y, rows=128)\n", "")
        anchor = "_LOGGED = set()\n"
        assert text.count(anchor) == 1
        text = text[:start] + body + text[stop:]
        return text.replace(anchor, anchor + "_ROW_REDUCE_SCATTER_CALLS = 0\n", 1)
    return text[:start] + body + text[stop:]


def seed(reference, candidate, args):
    count = 0
    prefixes = ("TRITON_CACHE_DIR=", "TORCH_EXTENSIONS_DIR=")
    paths = [Path(a.split("=", 1)[1]) for a in args if a.startswith(prefixes)]
    for cache in paths:
        relative = Path("runtime") / cache.relative_to("/task")
        old, new = reference / relative, candidate / relative
        for path in old.rglob("*"):
            if path.is_symlink():
                raise ValueError("Unexpected symlink in the compiler cache")
            if not path.is_file() or path.name == "lock" or path.suffix in (".lock", ".tmp"):
                continue
            destination = new / path.relative_to(old)
            if not destination.exists():
                destination.parent.mkdir(exist_ok=True, parents=True)
                copy2(path, destination)
                count += 1
    return count


def normalized_launch(args, root):
    result = [value.replace(str(root), "/reference-stage") for value in args]
    result[result.index("--name") + 1] = "normalized"
    label, = (i for i, value in enumerate(result) if value.startswith("task18.run="))
    result[label] = "task18.run=normalized"
    return result


def selected_hc_module(stage, args):
    value, = (a.removeprefix("PYTHONPATH=") for a in args if a.startswith("PYTHONPATH="))
    for entry in map(Path, value.split(":")):
        if entry.is_relative_to("/task"):
            prefix = entry.relative_to("/task")
            candidate = stage / "runtime" / prefix / "hc_row_shard.py"
            if candidate.is_file():
                assert digest(candidate) == HC_ROW
                return candidate
    raise ValueError("The pinned runtime does not resolve an hc_row_shard overlay")


def stage(reference, base, candidate, sublayers=False, attention=False, aligned_attention=False,
          deterministic_collectives=False, row_reduce_scatter=False, aicpu_row_group=False,
          aicpu_row_all_reduce=False):
    from stage_cold64_greedy_replay import prepare

    assert not any(candidate.iterdir())
    assert (reference / "formal.exit").read_text().strip() == "0"
    assert all(digest(reference / k) == v for k, v in PINS.items())
    prepare(base, candidate, target_only=True)
    entries = {}
    for line in (candidate / "inputs.sha256").read_text().splitlines():
        wanted, name = line.split(maxsplit=1)
        entries[name] = wanted
    original = shlex.split((reference / "launch.sh").read_text())
    args = shlex.split((candidate / "launch.sh").read_text())
    assert normalized_launch(original, reference) == normalized_launch(args, candidate)
    pin, = (token.split(":")[0] for token in args if token.endswith(f":{DESTINATION}:ro"))
    model = Path(pin)
    if aligned_attention and not attention:
        raise ValueError("Aligned attention taps need attention diagnostics")
    if deterministic_collectives and not aligned_attention:
        raise ValueError("The reduction contrast needs the aligned attention diagnostics")
    if aicpu_row_all_reduce and (row_reduce_scatter or not aicpu_row_group):
        raise ValueError("The localized AllReduce and ReduceScatter probes are separate arms")
    if aicpu_row_group and (deterministic_collectives or not aligned_attention
                            or not (row_reduce_scatter or aicpu_row_all_reduce)):
        raise ValueError("Use the AI_CPU row group without process-wide determinism")
    if row_reduce_scatter and not (aligned_attention and (deterministic_collectives or aicpu_row_group)):
        raise ValueError("Row-scatter comparison needs aligned diagnostics and a reduction mode")
    if attention and not sublayers:
        raise ValueError("Attention taps need the resolved HC row scope")
    model.write_text(bind(model, sublayers=sublayers, attention=attention,
                          aligned_attention=aligned_attention,
                          row_reduce_scatter=row_reduce_scatter or aicpu_row_all_reduce,
                          aicpu_row_group=aicpu_row_group))
    changed = []
    if sublayers:
        hc_row = selected_hc_module(candidate, args)
        hc_row.write_text(bind_hc_row(hc_row, aligned_attention=aligned_attention,
                                      row_reduce_scatter=row_reduce_scatter, aicpu_row_group=aicpu_row_group,
                                      aicpu_row_all_reduce=aicpu_row_all_reduce))
        changed.append(hc_row)
    seeds = seed(reference, candidate, args)

    probe = candidate / "runtime/greedy-replay"
    for name in (OBSERVER, WORKLOAD):
        copy2(Path(__file__).with_name(name), probe / name)
    assert not (probe / "samples.jsonl").exists()
    (candidate / "runtime/baseline/sglang").mkdir(exist_ok=True, parents=True)
    name = f"task18-sglang-cold64-layer-replay-{candidate.name.rsplit('.',1)[-1]}"
    args[args.index("--name") + 1] = name
    label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
    args[label] = "task18.run=" + name
    idx = args.index(IMAGE)
    args[idx:idx] = ["-v", f"{probe / OBSERVER}:/sgl-workspace/sglang/python/{OBSERVER}:ro"]
    if deterministic_collectives:
        assert not any(token.startswith("HCCL_DETERMINISTIC=") for token in original)
        args[idx:idx] = ["-e", "HCCL_DETERMINISTIC=true"]
    if aicpu_row_group:
        assert "HCCL_OP_EXPANSION_MODE=AIV" in original
        assert not any(token.startswith("HCCL_DETERMINISTIC=") for token in original)
    assert args[-1] == original[-1]
    (candidate / "name").write_text(name + "\n")
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    notes = json.loads(review.read_bytes())
    notes["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(notes, indent=2) + "\n")

    script = candidate / "run_sglang_a3_tail_formal.sh"
    text = script.read_text()
    old = "/task/greedy-replay/probe_cold64_greedy_replay.py"
    assert text.count(old) == 1
    text = text.replace(old, "/task/greedy-replay/" + WORKLOAD)
    if sublayers:
        assert text.count("samples.jsonl --target-only") == 1
        text = text.replace("samples.jsonl --target-only",
                            f"samples.jsonl --target-only --expected-hc-sha256 {digest(hc_row)}")
    if deterministic_collectives:
        text = text.replace("samples.jsonl --target-only",
                            "samples.jsonl --target-only --verify-deterministic-collectives", 1)
    if aicpu_row_group:
        text = text.replace("samples.jsonl --target-only",
                            "samples.jsonl --target-only --verify-aicpu-row-group", 1)
    script.write_text(text)
    for p in (candidate / "name", launcher, review, model, probe / OBSERVER, probe / WORKLOAD, script, *changed):
        entries[p.relative_to(candidate).as_posix()] = digest(p)
    (candidate / "inputs.sha256").write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=candidate, check=True)
    subprocess.run(["bash", "-n", script], check=True)
    return {"original_model_sha256": MODEL, "model_overlay_sha256": digest(model),
            "candidate_launch_sha256": digest(launcher), "observer_sha256": digest(probe / OBSERVER),
            "existing_compiler_seeds": seeds, "sublayers": sublayers, "attention": attention,
            "aligned_attention": aligned_attention,
            "deterministic_collectives": deterministic_collectives,
            "row_reduce_scatter": row_reduce_scatter,
            "aicpu_row_group": aicpu_row_group,
            "aicpu_row_all_reduce": aicpu_row_all_reduce,
            "hc_row_overlay_sha256": digest(changed[0]) if changed else None,
            "hc_row_module": changed[0].relative_to(candidate).as_posix() if changed else None,
            "scope": "Cold single-request layer snapshots. Same target-only backend, fixture and serving config."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--sublayers", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--aligned-attention", action="store_true")
    parser.add_argument("--deterministic-collectives", action="store_true")
    parser.add_argument("--row-reduce-scatter", action="store_true")
    parser.add_argument("--aicpu-row-group", action="store_true")
    parser.add_argument("--aicpu-row-all-reduce", action="store_true")
    a = parser.parse_args()
    args = (path.resolve(strict=True) for path in (a.reference, a.base, a.candidate))
    print(json.dumps(stage(*args, sublayers=a.sublayers, attention=a.attention,
                           aligned_attention=a.aligned_attention,
                           deterministic_collectives=a.deterministic_collectives,
                           row_reduce_scatter=a.row_reduce_scatter, aicpu_row_group=a.aicpu_row_group,
                           aicpu_row_all_reduce=a.aicpu_row_all_reduce), indent=2))
