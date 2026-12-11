"""Observe the first cold 64K draft forward and sampler outside ACLGraph capture."""

import ast
from hashlib import sha256


SOURCE_SHA256 = "04c13c5eb52b7db15f87e6f45f04784ad710d07c47d9f14bda0227e92f442a24"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_draft.py"
LINEAR_DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/layers/linear.py"
LINEAR_SHA256 = "ec5fe0360562bd056de8b07e496c822444dcc8d5831fab2ecc589b15b44145a5"
REPLAY_IDS = ("task18-verify-prefix-5eb392644a94-dp0-r1", "task18-verify-prefix-5eb392644a94-dp0-r2")
ANCHOR = "        return DraftProposal(\n"


def bind_first_draft_boundary(source, *, stage_snapshots=False):
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Draft proposal module does not match the running image")
    text = source.decode()
    scope, = (n for n in ast.walk(ast.parse(text))
              if isinstance(n, ast.FunctionDef) and n.name == "propose")
    lines = text.splitlines(keepends=True)
    first, last = scope.lineno - 1, scope.end_lineno
    body = "".join(lines[first:last])
    if body.count(ANCHOR) != 1:
        raise ValueError("Draft proposal return changed")
    trace = f"""        if bs == 1 and len(batch.reqs) == 1 and batch.reqs[0].rid in {REPLAY_IDS!r}:
            rid = batch.reqs[0].rid
            seen = getattr(self, "_task18_first_draft_seen", set())
            if rid not in seen:
                import hashlib
                import json

                def describe(tensor):
                    value = tensor.detach().cpu().contiguous()
                    raw = value.view(torch.uint8).numpy().tobytes()
                    return {{
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }}

                observed = {{
                    "rank": torch.distributed.get_rank(),
                    "request_id": rid,
                    "prefix_tokens": int(batch.seq_lens[0].item()),
                    "folded_sampler": folded,
                    "draft_graph": fwd.can_run_graph,
                    "greedy_draft": draft_block.greedy_draft,
                    "draft_ids": describe(draft_block_ids),
                    "draft_hidden": describe(fwd.raw_hidden),
                    "base_logits": None if folded else describe(base_logits),
                    "draft_tokens": describe(draft_block.draft_tokens),
                }}
                print("TASK18_FIRST_DRAFT_BOUNDARY " + json.dumps(observed, sort_keys=True), flush=True)
                seen.add(rid)
                self._task18_first_draft_seen = seen
"""
    result = "".join(lines[:first]) + body.replace(ANCHOR, trace + ANCHOR) + "".join(lines[last:])
    if stage_snapshots:
        hidden_ready = '        if self.sample_from_anchor:\n            expected_rows = bs * gamma\n'
        assert result.count(hidden_ready) == 1
        stage_read = f"""        if bs == 1 and len(batch.reqs) == 1 and batch.reqs[0].rid in {REPLAY_IDS!r}:
            rid = batch.reqs[0].rid
            observed = getattr(self, "_task18_draft_stage_observed", set())
            if rid not in observed:
                import hashlib
                import json

                graph_rows = graph_runner.bs * self.query_token_num if draft_out.can_run_graph else None
                key = (raw_hidden.data_ptr(), graph_rows)
                saved = getattr(self.draft_model, "_task18_draft_graph_snapshots", {{}}).get(key)
                stages = None
                if draft_out.can_run_graph and saved is not None:
                    stages = {{}}
                    logical_rows = raw_hidden.shape[0]
                    for name, value in saved:
                        assert value.shape[0] >= logical_rows
                        actual = value[:logical_rows].detach().cpu().contiguous()
                        stages[name] = {{
                            "shape": list(actual.shape),
                            "dtype": str(actual.dtype),
                            "sha256": hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest(),
                        }}
                sample = {{
                    "request_id": rid,
                    "rank": torch.distributed.get_rank(),
                    "logical_rows": raw_hidden.shape[0],
                    "graph_rows": graph_rows,
                    "graph_output_matched": bool(draft_out.can_run_graph and saved is not None),
                    "stages": stages,
                }}
                print("TASK18_FIRST_DRAFT_STAGE_SNAPSHOTS " + json.dumps(sample, sort_keys=True), flush=True)
                observed.add(rid)
                self._task18_draft_stage_observed = observed
"""
        result = result.replace(hidden_ready, stage_read + hidden_ready)
    compile(result, DESTINATION, "exec")
    return result


def bind_draft_stage_model(source, *, attention_snapshots=False):
    from prepare_cold64_draft_wob_aicpu import DRAFT_DESTINATION, DRAFT_MODEL_PIN

    if sha256(source).hexdigest() != DRAFT_MODEL_PIN:
        raise ValueError("Draft model snapshot source changed")
    text = source.decode()
    model, = (n for n in ast.parse(text).body
              if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4ForCausalLMDSpark")
    node, = (n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_impl")
    lines = text.splitlines(keepends=True)
    first, last = node.lineno - 1, node.end_lineno
    body = "".join(lines[first:last])
    edits = {
        "        x = input_embeds\n": """        x = input_embeds
        stage_snapshots = None
        if _is_npu and get_is_capture_mode() and forward_batch.forward_mode.is_target_verify():
            stage_snapshots = [
                ("positions", positions.detach().clone()),
                ("embedding", x.detach().clone()),
            ]
""",
        "                    x, pre = stage(positions, x, forward_batch, pre)\n": """                    x, pre = stage(positions, x, forward_batch, pre)
                    if stage_snapshots is not None:
                        stage_snapshots.append((f"stage_{stage.stage_id}_hidden", x.detach().clone()))
                        if isinstance(pre, torch.Tensor):
                            stage_snapshots.append((f"stage_{stage.stage_id}_hc_pre", pre.detach().clone()))
""",
        "        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)\n": """        if stage_snapshots is not None:
            registry = getattr(self, "_task18_draft_graph_snapshots", None)
            if registry is None:
                registry = self._task18_draft_graph_snapshots = {}
            registry[(x.data_ptr(), forward_batch.input_ids.shape[0])] = stage_snapshots
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
""",
    }
    for old, new in edits.items():
        assert body.count(old) == 1
        body = body.replace(old, new, 1)
    result = "".join(lines[:first]) + body + "".join(lines[last:])
    if attention_snapshots:
        result = bind_first_stage_attention(result)
    compile(result, DRAFT_DESTINATION, "exec")
    return result


def bind_first_stage_attention(text):
    context = "                    x, pre = stage(positions, x, forward_batch, pre)\n"
    assert text.count(context) == 1
    text = text.replace(context, """                    attention_trace = stage_snapshots if stage.stage_id == 0 else None
                    if attention_trace is not None:
                        stage.self_attn._task18_attention_snapshots = attention_trace
                    try:
                        x, pre = stage(positions, x, forward_batch, pre)
                    finally:
                        if attention_trace is not None:
                            del stage.self_attn._task18_attention_snapshots
""")
    cls, = (node for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef) and node.name == "DSparkAttention")
    method, = (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    lines = text.splitlines(keepends=True)
    start, end = method.lineno - 1, method.end_lineno
    body = "".join(lines[start:end])
    edits = {
        "        pool = _resolve_dspark_pool()\n": """        trace = getattr(self, "_task18_attention_snapshots", None)
        if trace is not None:
            trace.append(("stage_0_attn_input", hidden_states.detach().clone()))
        pool = _resolve_dspark_pool()
""",
        "        attn_sink = self._local_attn_sink(self.n_local_heads if exact_npu_heads else None)\n": """        if trace is not None:
            trace.append(("stage_0_q", q[:, : self.n_local_heads].detach().clone()))
            trace.append(("stage_0_kv", kv.detach().clone()))
        attn_sink = self._local_attn_sink(self.n_local_heads if exact_npu_heads else None)
""",
        "        if not _is_npu:\n            fused_rope_inplace(\n": """        if trace is not None:
            trace.append(("stage_0_attention", o.detach().clone()))
        if not _is_npu:
            fused_rope_inplace(
""",
        "        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)\n": """        if trace is None:
            out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
        else:
            trace.append(("stage_0_wo_b_input", value.detach().clone()))
            self.wo_b._task18_wo_b_snapshots = trace
            try:
                out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
            finally:
                del self.wo_b._task18_wo_b_snapshots
            trace.append(("stage_0_wo_b_output", out.detach().clone()))
""",
    }
    for old, new in edits.items():
        assert body.count(old) == 1
        body = body.replace(old, new, 1)
    return "".join(lines[:start]) + body + "".join(lines[end:])


def bind_wo_b_linear(source):
    if sha256(source).hexdigest() != LINEAR_SHA256:
        raise ValueError("RowParallelLinear source changed")
    text = source.decode()
    cls, = (n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "RowParallelLinear")
    method, = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    lines = text.splitlines(keepends=True)
    start, end = method.lineno - 1, method.end_lineno
    body = "".join(lines[start:end])
    anchor = "                output = get_parallel().attn_tp_group.all_reduce(output_parallel)\n"
    assert body.count(anchor) == 1
    body = body.replace(anchor, """                trace = getattr(self, "_task18_wo_b_snapshots", None)
                if trace is not None:
                    trace.append(("stage_0_wo_b_partial", output_parallel.detach().clone()))
""" + anchor)
    result = "".join(lines[:start]) + body + "".join(lines[end:])
    compile(result, LINEAR_DESTINATION, "exec")
    return result
