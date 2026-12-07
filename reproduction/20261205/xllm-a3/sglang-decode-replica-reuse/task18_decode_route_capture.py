"""Collect active FuseEP routes from a bounded set of target graph replays."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from time import monotonic_ns
from typing import Any


_CURRENT = ContextVar("task18_decode_route_capture", default=None)
_OUTPUT = os.environ.get("SGLANG_TASK18_DECODE_ROUTE_CAPTURE_DIR")
LAYER_COUNT = 40
SAMPLES_PER_RANK = 6


@dataclass
class RouteCapture:
    rank: int | None = None
    ids: Any = None
    active: Any = None
    layers: set[int] = field(default_factory=set)


def new_capture(runner, num_tokens):
    if (
        _OUTPUT
        and not runner.model_runner.is_draft_worker
        and not runner.enable_torch_compile
        and runner.capture_forward_mode.is_target_verify()
        and runner.captured_req_width == 5
        and 5 <= num_tokens <= 20
    ):
        return RouteCapture()


@contextmanager
def capture_scope(state):
    token = _CURRENT.set(state)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def collect(layer, ids, active, group):
    state = _CURRENT.get()
    if state is None or layer.num_experts != 400 or layer.top_k != 6:
        return
    layer_id = layer.layer_id
    rows, width = ids.shape
    if not 0 <= layer_id < LAYER_COUNT or not 2 <= rows <= 20 or width != 6:
        return
    if active.shape != (rows,) or group.size() != 16:
        return
    if state.ids is None:
        state.rank = group.rank()
        state.ids = ids.new_empty((LAYER_COUNT, rows, width))
        state.active = active.new_empty((LAYER_COUNT, rows))
    if (rows, width) != state.ids.shape[1:] or group.rank() != state.rank:
        return
    state.ids[layer_id].copy_(ids)
    state.active[layer_id].copy_(active)
    state.layers.add(layer_id)


def register(runner, key, state):
    if state is None:
        return
    if not hasattr(runner, "_task18_decode_route_shapes"):
        runner._task18_decode_route_shapes = {}
    runner._task18_decode_route_shapes[key] = state


def begin_replay(runner, key, batch):
    if not _OUTPUT or getattr(runner, "_task18_route_samples", 0) >= SAMPLES_PER_RANK:
        return
    if not batch.forward_mode.is_target_verify() and not batch.forward_mode.is_idle():
        return
    if not (Path(_OUTPUT) / "ARMED").is_file():
        return
    shapes = getattr(runner, "_task18_decode_route_shapes", {})
    state = shapes.get(key)
    if state is not None and state.layers == set(range(LAYER_COUNT)):
        return state, monotonic_ns()


def publish(runner, key, batch, started):
    if started is None:
        return
    state, start_ns = started
    finished_submit_ns = monotonic_ns()
    ordinal = getattr(runner, "_task18_route_samples", 0)
    runner._task18_route_samples = ordinal + 1
    target = Path(_OUTPUT) / f"ep{state.rank:02d}-replay{ordinal:02d}.json"
    pending = target.with_suffix(".json.next")
    try:
        if target.exists():
            raise ValueError("Probe would replace an existing sample")
        record = {
            "scope": "diagnostic only",
            "ep_rank": state.rank,
            "ordinal": ordinal,
            "graph_key": str(key),
            "forward_mode": batch.forward_mode.name,
            "global_forward_mode": getattr(batch.global_forward_mode, "name", None),
            "global_dp_rows": list(batch.global_num_tokens_cpu or ()),
            "local_batch_size": batch.batch_size,
            "before_submit_monotonic_ns": start_ns,
            "after_submit_monotonic_ns": finished_submit_ns,
            "physical_ids": state.ids.cpu().tolist(),
            "active_rows": state.active.cpu().tolist(),
        }
        record["after_copy_monotonic_ns"] = monotonic_ns()
        pending.write_text(json.dumps(record, separators=(",", ":")) + "\n")
        pending.replace(target)
    except Exception as error:
        # Recording failure preserves the graph result and is visibly incomplete.
        print(f"TASK18 decode route diagnostic failed: {type(error).__name__}: {error}", flush=True)
