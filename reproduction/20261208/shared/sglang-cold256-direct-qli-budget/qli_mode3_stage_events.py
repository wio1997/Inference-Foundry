"""Sample the current-stream dependencies of the selected eager mode-3 QLI."""

from collections import Counter, deque
import json
import os
from pathlib import Path
from time import time_ns

import torch


OUTPUT = os.environ.get("SGLANG_TASK18_MODE3_BUDGET_DIR")
LEADERS = (0, 4, 8, 12)
PHASES = ("query_and_weights", "native_indexer", "finalize_local", "gather_indices", "full_valid_lengths")
_SERIAL = Counter()
_PENDING = deque()


class StageEvents:
    def __init__(self, sample):
        self.sample = sample
        self.events = tuple(torch.npu.Event(enable_timing=True) for _ in range(len(PHASES) + 1))
        self.events[0].record()

    def mark(self, index):
        self.events[index].record()

    def finish(self):
        self.events[-1].record()
        _PENDING.append(self)


def _drain():
    while _PENDING and _PENDING[0].events[-1].query():
        trace = _PENDING.popleft()
        timings = {phase: begin.elapsed_time(end)
                   for phase, begin, end in zip(PHASES, trace.events, trace.events[1:])}
        data = {**trace.sample, **timings}
        path = Path(OUTPUT) / f"mode3-rank-{data['rank']}.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(data, separators=(",", ":")) + "\n")


def begin_mode3_sample(partition, mode, has_lengths):
    if not OUTPUT or mode != 3 or partition.tp_rank not in LEADERS:
        return None
    _drain()
    plan = partition.plan
    bucket = plan.global_end // 32768
    group = (partition.tp_rank, plan.ratio, bucket)
    _SERIAL[group] += 1
    if _SERIAL[group] % 32 != 1 or len(_PENDING) >= 48:
        return None
    return StageEvents({
        "wall_ns": time_ns(), "mode": mode, "rank": partition.tp_rank, "ratio": plan.ratio,
        "global_end": plan.global_end, "causal_end": plan.causal_end,
        "local_rows": plan.rows, "all_rows": plan.total_rows,
        "has_lengths": bool(has_lengths), "bucket_call_ordinal": _SERIAL[group],
    })
