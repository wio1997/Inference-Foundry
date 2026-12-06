"""Exercise positive and negative pure-Decode profiler membership gates."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys

from map_member_profile import scheduler_membership
from profile_member import profile_member


rid = "task18-mixed-proof"
identity = {
    "rank": 8, "dp_rank": 2, "scope": "batch", "batch_size": 4, "mode": "decode", "step": 22,
    "clock": "host-monotonic", "request_ids": [rid], "global_extend_for_profile": False,
}
rows = [
    dict(identity, phase="scheduler.run_batch", scheduler_step=279, graph_flag=True, start_ns=10, end_ns=90),
    dict(identity, phase="worker.forward_call", start_ns=20, end_ns=80),
    dict(identity, phase="profiler.member", source="profile_member.py/marker-recorded",
         name=f"Mixed_member/decode/{rid}/TP8/step22/iter279", scheduler_step=279, start_ns=40, end_ns=60),
]
scheduler_membership(list(enumerate(rows, 1)))
for index, update in ((0, {"graph_flag": False}), (2, {"global_extend_for_profile": True}), (2, {"batch_size": 3})):
    changed = deepcopy(rows)
    changed[index].update(update)
    try:
        scheduler_membership(list(enumerate(changed, 1)))
    except ValueError:
        continue
    raise AssertionError("incorrect marker accepted")

with patch.dict(os.environ, {"SGLANG_SHORT_DECODE_PROFILE": "1"}):
    for mode, batch, extend, rank, expected in (
        ("decode", 4, False, 8, True), ("decode", 4, True, 8, False),
        ("decode", 4, None, 8, False), ("decode", 3, False, 8, False),
        ("decode", 4, False, 9, False), ("prefill", 4, False, 8, False),
    ):
        scheduler = SimpleNamespace(forward_ct=279)
        recorded = []
        trace = SimpleNamespace(
            role="mixed", ranks={"rank": rank, "dp_rank": 2}, rid=rid, path=Path("/unused"),
            add=lambda *args, **kwargs: recorded.append(args),
        )
        calls = []
        def invoke():
            calls.append(True)
            return "result"
        with patch.dict(sys.modules, {"torch": None, "torch_npu": None}):
            fields = dict(identity, mode=mode, batch_size=batch, global_extend_for_profile=extend)
            assert profile_member(scheduler, trace, invoke, (), {}, fields) == "result"
        assert calls == [True]
        assert bool(getattr(scheduler, "_profile_member_attempted", False)) == expected
        assert bool(recorded) == expected
print("Pure Decode selector and graph-linked mapper gates passed")
