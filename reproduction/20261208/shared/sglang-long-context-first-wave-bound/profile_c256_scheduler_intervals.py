"""Record host scheduler work between two same-prefix Prefill steps."""

from functools import wraps
import json
from pathlib import Path
from time import monotonic_ns, time_ns

from profile_c256_first_prefill import geometry


ROOT = Path("/task/c256-scheduler-intervals")
MAX_EVENTS = 768


def describe(batch):
    if batch is None:
        return {}
    return {"mode": batch.forward_mode.name, "step": getattr(batch, "forward_iter", None),
            "requests": len(batch.reqs), "extend_tokens": getattr(batch, "extend_num_tokens", None)}


def log(state, label, start, end, batch):
    if len(state["events"]) < MAX_EVENTS:
        state["events"].append({"stage": label, "start_ns": start, "end_ns": end, **batch})
    else:
        state["truncated"] = True


def finish(scheduler, state, reason):
    scheduler._task18_interval_trace = None
    scheduler._task18_interval_done = True
    state["reason"] = reason
    with (ROOT / "intervals.json.next").open("x") as f:
        json.dump(state, f)
        f.write("\n")
    (ROOT / "intervals.json.next").replace(ROOT / "intervals.json")


def trace_stage(label):
    def decorate(func):
        @wraps(func)
        def timed(scheduler, *args, **kwargs):
            state = getattr(scheduler, "_task18_interval_trace", None)
            if state is None:
                return func(scheduler, *args, **kwargs)
            if label in ("dispatch", "recycle"):
                batch = args[0] if args else kwargs.get("batch")
            elif label == "sample":
                batch = args[1] if len(args) > 1 else kwargs.get("batch")
            else:
                batch = None
            info = describe(batch)
            start = monotonic_ns()
            result = func(scheduler, *args, **kwargs)
            end = monotonic_ns()
            if label == "select":
                info = describe(result.batch_to_run)
            elif label == "dispatch":
                info["step"] = getattr(batch, "forward_iter", None)
            if getattr(scheduler, "_task18_interval_trace", None) is state:
                log(state, label, start, end, info)
                if state["truncated"]:
                    finish(scheduler, state, "event_limit")
            return result

        return timed

    return decorate


def trace_segment(scheduler, label, function, *args, **kwargs):
    state = getattr(scheduler, "_task18_interval_trace", None)
    if state is None:
        return function(*args, **kwargs)
    start = monotonic_ns()
    result = function(*args, **kwargs)
    log(state, label, start, monotonic_ns(), {"step": getattr(scheduler, "forward_ct", None)})
    return result


def trace_worker(scheduler, batch, worker, kwargs):
    if getattr(scheduler, "_task18_interval_done", False):
        return worker(batch, **kwargs)
    state = getattr(scheduler, "_task18_interval_trace", None)
    anchor = geometry(scheduler, batch, paired=True)
    if state is None:
        if not anchor or anchor["locally_running_requests"] != 0:
            return worker(batch, **kwargs)
        from sglang.srt.runtime_context import get_parallel

        rank = get_parallel()
        if (rank.tp_rank, rank.attn_dp_rank, rank.attn_tp_rank) != (4, 1, 0):
            scheduler._task18_interval_done = True
            return worker(batch, **kwargs)
        state = {"tp_rank": 4, "attn_dp_rank": 1, "first": anchor, "events": [], "truncated": False}
        scheduler._task18_interval_trace = state
    complete = bool(anchor and anchor["locally_running_requests"] == 1)
    start = monotonic_ns()
    if not state["events"]:
        state["begin_ns"] = start
        state["begin_wall_ns"] = time_ns()
    if complete:
        state.update(second=anchor, end_ns=start, end_wall_ns=time_ns())
    result = worker(batch, **kwargs)
    log(state, "worker", start, monotonic_ns(), describe(batch))
    if complete:
        finish(scheduler, state, "second_prefill")
    return result
