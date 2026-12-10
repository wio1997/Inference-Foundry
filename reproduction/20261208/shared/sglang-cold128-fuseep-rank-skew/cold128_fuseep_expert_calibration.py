"""Collect large-Prefill expert counts from the existing FuseEP output."""

import json
from collections import deque
from pathlib import Path
from time import time

import torch


_RUNTIME = Path("/task")
_PREFILL_TOKENS = (8192, 8192, 8192, 8192)
_LAYERS = 20
_WINDOW_SECONDS = 70
_STRIDE = 3
_START = None
_ordinal = -1
_active_sample = None
_pending = deque()


def formal_start():
    global _START
    if _START is None:
        for path in (_RUNTIME / "results/sglang").glob("*/phase_boundaries.jsonl"):
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    if (row["input_tokens"], row["phase"], row["stage"]) == (131072, "formal", "before_CLI"):
                        _START = row["wall_epoch_seconds"]
                        return _START
    return _START


def flush(rank):
    rows = []
    while _pending and _pending[0][-1].query():
        ticket, values, _ = _pending.popleft()
        rows.append(json.dumps(dict(ticket, received=values.cpu().tolist()), separators=(",", ":")) + "\n")
    if rows:
        with (_RUNTIME / "fuseep-rank-skew" / f"rank-{rank:02}.jsonl").open("a") as out:
            out.writelines(rows)


def sample(layer, global_tokens, rank, extend, source_rows):
    global _ordinal, _active_sample
    if layer == 0:
        if _pending:
            flush(rank)
        _active_sample = None
        if extend and tuple(global_tokens or ()) == _PREFILL_TOKENS:
            start = formal_start()
            if start is not None and 0 <= time() - start <= _WINDOW_SECONDS:
                _ordinal += 1
                if _ordinal % _STRIDE == 0:
                    _active_sample = _ordinal
    if _active_sample is not None and 0 <= layer < _LAYERS:
        assert tuple(global_tokens or ()) == _PREFILL_TOKENS
        return {"ordinal": _active_sample, "layer": layer, "rank": rank,
                "batch_tokens": _PREFILL_TOKENS, "source_rows": source_rows}
    return None


def before_dispatch(ticket, capacity):
    if ticket is not None:
        ticket["capacity"] = capacity
    return None


def after_dispatch(ticket, before, ids, active, counts):
    if ticket is None:
        return
    assert counts.numel() == 25
    observed = counts.detach().clone()
    done = torch.npu.Event()
    done.record()
    _pending.append((ticket, observed, done))
