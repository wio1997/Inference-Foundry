import ast
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

method, = [n for n in ast.walk(ast.parse(Path("/probe.py").read_text()))
           if isinstance(n, ast.FunctionDef) and n.name == "propose"]
tokens = torch.arange(4, dtype=torch.int64).reshape(1, 4)
hidden = torch.ones((4, 6), dtype=torch.bfloat16)
scope = dict(torch=torch, unwrap_lora_layer=lambda module: module,
             sample_draft_block=lambda **kwargs: NS(draft_tokens=tokens, greedy_draft=True),
             DraftProposal=NS, DraftBlockResult=NS)
scope.update({name: object for name in ("ScheduleBatch", "DFlashDraftInputV2", "VerifyWindow")})
exec(compile(ast.Module(body=[method], type_ignores=[]), "mounted_draft.py", "exec"), scope)
torch.distributed.get_rank = lambda: 0
model = NS(embed_tokens=object(), confidence_head=None, markov_head=object(),
           compute_base_logits=lambda value: (value.clone(), None))
owner = NS(draft_model=model, gamma=4, sample_from_anchor=False,
           _run_forward=lambda **kwargs: NS(draft_block_ids=tokens, raw_hidden=hidden,
                                            draft_hidden_3d=hidden.reshape(1, 4, -1), can_run_graph=True),
           _base_logits_context=nullcontext, _noise=None, _tp_sync=None,
           _greedy_draft=True, _sharded_accept=False, _acceptance_estimator=None)

def sample(rid, folded):
    scope["envs"] = NS(SGLANG_DSPARK_FOLDED_PROPOSAL=NS(get=lambda: folded))
    owner._draft_sampler = NS(out=tokens.flatten(), step_logits=None,
        params=NS(greedy_mask=torch.ones(1, dtype=torch.bool), temperatures=torch.ones(1)),
        acceptance_features_out=None, confidence_out=None, verify_ids=None) if folded else None
    batch = NS(reqs=[NS(rid=rid)], seq_lens=torch.tensor([65536]))
    return scope["propose"](owner, batch=batch, draft_input=None, verify_window=None, bs=1,
                            device="cpu", target_model=None, sampling_info=None)

first, second = ("task18-verify-prefix-5eb392644a94-dp0-r1", "task18-verify-prefix-5eb392644a94-dp0-r2")
captured = StringIO()
with redirect_stdout(captured):
    for rid, folded in ((first, False), (first, False), ("unrelated", False), (second, True)):
        assert torch.equal(sample(rid, folded).draft_block.draft_tokens, tokens)
events = [json.loads(line.split(" ", 1)[1]) for line in captured.getvalue().splitlines()]
assert [e["request_id"] for e in events] == [first, second]
assert [e["folded_sampler"] for e in events] == [False, True]
assert events[0]["base_logits"]["shape"] == [1, 4, 6] and events[1]["base_logits"] is None
assert events[0]["draft_hidden"] == events[1]["draft_hidden"]
assert events[0]["draft_tokens"] == events[1]["draft_tokens"]
print("Staged proposal traced one eager and one folded request; duplicate and unrelated requests ignored.")
