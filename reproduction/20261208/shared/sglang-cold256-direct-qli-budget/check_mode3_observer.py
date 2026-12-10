"""Exercise the emitted QLI wrapper on CPU with recorded event boundaries."""

import argparse
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


class Event:
    ticks = 0

    def __init__(self, enable_timing):
        assert enable_timing
        self.tick = None

    def record(self):
        assert self.tick is None
        type(self).ticks += 1
        self.tick = type(self).ticks

    def query(self):
        return self.tick is not None

    def elapsed_time(self, other):
        assert self.tick < other.tick
        return float(other.tick - self.tick)


def check(original, emitted, destination):
    destination.mkdir()
    os.environ["SGLANG_TASK18_MODE3_BUDGET_DIR"] = str(destination)
    torch.npu = SimpleNamespace(Event=Event)
    from qli_mode3_stage_events import PHASES, begin_mode3_sample

    def call_stub(bindings, plan, *args, **kwargs):
        assert plan.rows == 2048 and kwargs["mode"] == 3
        data = torch.arange(plan.rows * 512, dtype=torch.int32).reshape(plan.rows, 1, 512)
        data[::2, 0, 0] = -1
        return data, None

    def wrapper(path):
        tree = ast.parse(path.read_text(), filename=str(path))
        tree.body = [fn for fn in tree.body if getattr(fn, "name", None) == "prepare_local_qli"]
        state = dict(torch=torch, call_local_qli=call_stub, begin_mode3_sample=begin_mode3_sample)
        exec(compile(tree, str(path), "exec"), state)
        return state["prepare_local_qli"]

    plan = SimpleNamespace(world=4, start=0, end=2048, rows=2048, total_rows=8192,
                           ratio=1, global_end=262144, causal_end=256000)
    part = SimpleNamespace(plan=plan, tp_rank=0, bindings=None, metadata=None, virtual_pages=None)
    values = torch.arange(8192, dtype=torch.float32).view(-1, 1)
    ids = torch.arange(8192, dtype=torch.int32)
    options = dict(mode=3, candidates=None, candidate_blocks=2048, candidate_block_size=8, topk=512,
                   quantize_query=lambda x: (x, x), finalize_indices=lambda x, y, r: x,
                   gather_into=lambda full, shard: full.copy_(shard.repeat(4, 1)),
                   indices_output=None)

    def run(call, lengths):
        output, candidate = call(part, values, values, ids, None, None, None,
                                 lengths_output=lengths, **options)
        assert candidate is None
        return output

    old_lengths = torch.empty((8192, 1), dtype=torch.int32)
    new_lengths = torch.empty_like(old_lengths)
    old_call, new_call = map(wrapper, (original, emitted))
    expected = run(old_call, old_lengths)
    assert torch.equal(expected, run(new_call, new_lengths))
    assert torch.equal(old_lengths, new_lengths)
    assert torch.equal(expected, run(new_call, new_lengths))
    records = list(map(json.loads, (destination / "mode3-rank-0.jsonl").read_text().splitlines()))
    assert len(records) == 1 and records[0]["local_rows"] == 2048 and records[0]["has_lengths"]
    assert all(records[0][phase] == 1.0 for phase in PHASES)
    assert begin_mode3_sample(part, 2, True) is None
    return {"scope": "CPU fixture with mock events and QLI. Outputs and event order only.",
            "indices_checked": expected.numel(), "lengths_checked": new_lengths.numel(),
            "ordered_stages": list(PHASES), "non_mode3_ignored": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "emitted", "destination"):
        parser.add_argument(name, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
