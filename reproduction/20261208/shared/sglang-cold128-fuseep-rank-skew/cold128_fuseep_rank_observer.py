"""Sample existing FuseEP work on each rank during the first formal wave."""

import json
from collections import Counter
from pathlib import Path
from time import monotonic_ns, time

import torch


_RUNTIME = Path("/task")
_LAYER_SAMPLES = {0, 9, 19, 20, 29, 39}
_BATCH_SAMPLES = {4, 12, 20, 28, 36, 44, 52, 60}
_EXPERTS = 400
_formal_start = None
_ordinal = -1
_batch = None
_pending = []


def formal_start():
    global _formal_start
    if _formal_start is None:
        for path in (_RUNTIME / "results/sglang").glob("*/phase_boundaries.jsonl"):
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    if (row["input_tokens"], row["phase"], row["stage"]) == (131072, "formal", "before_CLI"):
                        _formal_start = row["wall_epoch_seconds"]
                        return _formal_start
    return _formal_start


def flush_ready(rank):
    if not _pending:
        return
    records = []
    while _pending and _pending[0][-1].query():
        meta, ids, active, counts, before, after, _ = _pending.pop(0)
        ids = ids.cpu().tolist()
        valid = active.cpu().tolist()
        by_expert = Counter(expert for row, enabled in zip(ids, valid, strict=True) if enabled for expert in row)
        assert all(0 <= expert < _EXPERTS for expert in by_expert)
        record = dict(meta, source_rows=len(ids), active_rows=sum(valid),
                      sent_by_expert=sorted(by_expert.items()), received=counts.cpu().tolist(),
                      dispatch_stream_ms=before.elapsed_time(after))
        records.append(record)
    if records:
        with (_RUNTIME / "fuseep-rank-skew" / f"rank-{rank:02}.jsonl").open("a") as stream:
            stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in records)


def sample(layer, global_tokens, rank, extend, source_rows):
    global _ordinal, _batch
    if layer == 0:
        if _pending:
            flush_ready(rank)
        _batch = None
        if extend and global_tokens and max(global_tokens) > 128:
            start = formal_start()
            if start is not None and 0 <= time() - start <= 48:
                _ordinal += 1
                if _ordinal in _BATCH_SAMPLES:
                    _batch = (_ordinal, tuple(global_tokens))
    if _batch is not None and layer in _LAYER_SAMPLES:
        ordinal, batch_tokens = _batch
        return {"ordinal": ordinal, "batch_tokens": batch_tokens, "layer": layer,
                "rank": rank, "global_tokens": list(global_tokens or ()), "submitted_rows": source_rows}
    return None


def before_dispatch(ticket, capacity):
    if ticket is None:
        return None
    before = torch.npu.Event(enable_timing=True)
    before.record()
    ticket["capacity"] = capacity
    ticket["launch_ns"] = monotonic_ns()
    return before


def after_dispatch(ticket, before, ids, active, counts):
    if ticket is None:
        return
    ticket["submit_return_ns"] = monotonic_ns()
    after = torch.npu.Event(enable_timing=True)
    after.record()
    ids = ids.detach().clone()
    active = active.detach().clone()
    counts = counts.detach().clone()
    done = torch.npu.Event()
    done.record()
    _pending.append((ticket, ids, active, counts, before, after, done))
