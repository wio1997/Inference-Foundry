"""Observe the first cold 64K draft forward and sampler outside ACLGraph capture."""

import ast
from hashlib import sha256


SOURCE_SHA256 = "04c13c5eb52b7db15f87e6f45f04784ad710d07c47d9f14bda0227e92f442a24"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_draft.py"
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


def bind_draft_stage_model(source):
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
    compile(result, DRAFT_DESTINATION, "exec")
    return result
