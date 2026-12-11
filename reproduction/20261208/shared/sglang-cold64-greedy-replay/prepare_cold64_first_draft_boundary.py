"""Observe the first cold 64K draft forward and sampler outside ACLGraph capture."""

import ast
from hashlib import sha256


SOURCE_SHA256 = "04c13c5eb52b7db15f87e6f45f04784ad710d07c47d9f14bda0227e92f442a24"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_draft.py"
REPLAY_IDS = ("task18-verify-prefix-5eb392644a94-dp0-r1", "task18-verify-prefix-5eb392644a94-dp0-r2")
ANCHOR = "        return DraftProposal(\n"


def bind_first_draft_boundary(source):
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
    compile(result, DESTINATION, "exec")
    return result
