"""Sample outer device events and matching per-step RequestOutput counters."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import time


ROOT = os.environ.get("DEEPINFER_TASK18_DECODE_STEP_TRACE_DIR")
CURRENT = ContextVar("task18_decode_trace", default=None)
STEP = 0
LIMIT = 512
STRIDE = 8


@dataclass
class Trace:
    step: int
    forward_events: tuple | None = None
    sample_events: tuple | None = None
    draft_bucket: int | None = None
    events: dict = field(default_factory=dict)


def begin(eligible):
    global STEP
    if not ROOT or not eligible or STEP >= STRIDE * LIMIT:
        return None
    STEP += 1
    return Trace(STEP) if STEP % STRIDE == 0 else None


@contextmanager
def recording(trace):
    if trace is None:
        yield
        return
    token = CURRENT.set(trace)
    try:
        yield
    finally:
        CURRENT.reset(token)


def draft_bucket(bucket):
    trace = CURRENT.get()
    if trace is not None:
        trace.draft_bucket = int(bucket)


@contextmanager
def _measurement(trace, name, event_factory):
    start = event_factory(enable_timing=True)
    stop = event_factory(enable_timing=True)
    start.record()
    yield
    stop.record()
    trace.events[name] = (start, stop)


def span(name, event_factory):
    trace = CURRENT.get()
    return nullcontext() if trace is None else _measurement(trace, name, event_factory)


def emit(trace, graph_size, batch_size, handles, rank, output_api):
    # Worker already waited for this step's sampling completion event.
    # The device durations remain local stream measurements.
    pairs = {"target_forward": trace.forward_events, "sample_total": trace.sample_events, **trace.events}
    timing = {name: pair[0].elapsed_time(pair[1]) for name, pair in pairs.items() if pair is not None}
    requests = []
    for value in handles:
        pointer = int(value)
        total = output_api.get_draft_tok(pointer)
        if total <= 1:
            continue
        proposed = total - 1
        accepted = output_api.get_accept_tok(pointer) - 1
        if accepted < 0 or accepted > proposed:
            raise ValueError("Invalid per-step speculative counts")
        requests.append({"request_id_sha256": sha256(output_api.get_request_id(pointer).encode()).hexdigest(),
                         "proposed": proposed, "accepted": accepted})
    row = {"wall_epoch_ns": time.time_ns(), "rank": rank, "driver_decode_index": trace.step,
           "active_requests": batch_size, "target_graph_rows": graph_size, "draft_graph_seqs": trace.draft_bucket,
           "device_ms": timing, "requests": requests}
    path = Path(ROOT) / f"decode-step-rank{rank}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as writer:
        writer.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
