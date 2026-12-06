"""Patch an isolated SGLang scheduler copy to collect explicitly selected requests."""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import threading
import time
import weakref
from functools import wraps
from pathlib import Path
from queue import SimpleQueue


RID_ENV = "SGLANG_REQUEST_TRACE_RID"
DIR_ENV = "SGLANG_REQUEST_TRACE_DIR"
ROLE_ENV = "SGLANG_REQUEST_TRACE_ROLE"
ROOM_ENV = "SGLANG_REQUEST_TRACE_ROOM"
TARGETS_ENV = "SGLANG_REQUEST_TRACE_TARGETS"
CLOCK_TAG_ENV = "SGLANG_REQUEST_TRACE_CLOCK_TAG"
CAPACITY = 16_384
MAX_INFLIGHT = 8
CLOCK = time.monotonic_ns
RID_FORMAT = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


NORMAL_QUEUE_CALLS = {
    "req.time_stats.set_wait_queue_entry_time()",
    "self.waiting_queue.append(req)",
    "move([req], self.waiting_queue)",
}
WORKER_CALLS = {"forward_batch_generation", "forward_batch_embedding"}
REQUIRED = {
    "__init__": ("self",),
    "_add_request_to_queue": ("self", "req"),
    "get_next_batch_to_run": ("self",),
    "run_batch": ("self", "batch"),
    "process_batch_result": ("self", "batch", "result"),
}

PD_SELECT = {
    "prefill": "get_next_disagg_prefill_batch_to_run",
    "decode": "get_next_disagg_decode_batch_to_run",
}
PD_MARKERS = {
    "prefill": {
        "set_prefill_bootstrap_queue_entry_time": ("bootstrap_entry", "Prefill bootstrap queue entry"),
        "set_bootstrap_done_time": ("bootstrap_done", "Prefill observed bootstrap success and acquired metadata slot"),
        "set_wait_queue_entry_time": ("wait_queue", "Prefill scheduler wait-queue entry"),
        "set_prefill_finished_time": ("prefill_finished", "Prefill result advanced past its last input chunk"),
        "set_prefill_transfer_queue_entry_time": ("transfer_entry", "Prefill local transfer queue entry"),
        "set_prefill_kv_transfer_finish_time": ("transfer_success", "Prefill observed successful transfer and cleared sender"),
        "set_completion_time": ("local_terminal", "Prefill local completion stamp"),
    },
    "decode": {
        "set_decode_prealloc_queue_entry_time": ("bootstrap_entry", "Decode preallocation queue entry"),
        "set_bootstrap_done_time": ("bootstrap_done", "Decode observed bootstrap WaitingForInput"),
        "set_decode_transfer_queue_entry_time": ("transfer_entry", "Decode local transfer queue entry"),
        "set_wait_queue_entry_time": ("wait_queue", "Decode scheduler wait-queue entry"),
        "set_decode_prebuilt_finish_time": ("prebuilt_finish", "Decode prepared the imported sequence"),
        "set_completion_time": ("local_terminal", "Decode local completion stamp"),
    },
}
PD_INTERVALS = {
    "prefill": {
        "bootstrap_done": ("bootstrap_entry", "Prefill bootstrap queue entry to observed bootstrap success"),
        "transfer_success": ("transfer_entry", "Prefill transfer queue entry to observed successful retirement"),
    },
    "decode": {
        "bootstrap_done": ("bootstrap_entry", "Decode preallocation queue entry to observed bootstrap success"),
        "transfer_entry": ("bootstrap_done", "Decode observed bootstrap success to transfer queue entry"),
    },
}

# The local terminal stamp can also be emitted on an abort or fast finish.
# Verify the observed role boundaries before describing a host path as covered.
PD_HOST_EVIDENCE = {
    "prefill": ("bootstrap_entry", "bootstrap_done", "wait_queue", "prefill_finished",
                "kv_send_call", "transfer_entry", "transfer_success", "local_terminal"),
    "decode": ("bootstrap_entry", "bootstrap_done", "transfer_entry", "kv_commit_call",
               "prebuilt_finish", "local_terminal"),
}


def normal_queue_hook(method):
    # Scope the hook to the ordinary scheduler queue. P/D entry is different.
    for node in ast.walk(method):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "self.disaggregation_mode == DisaggregationMode.NULL":
            candidates = [line for line in node.body if isinstance(line, ast.Expr)
                          and ast.unparse(line.value) in NORMAL_QUEUE_CALLS]
            if candidates:
                return candidates[-1]
    candidates = [line for line in method.body if isinstance(line, ast.Expr)
                  and ast.unparse(line.value) in NORMAL_QUEUE_CALLS]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("could not identify a straight-line ordinary queue admission hook")


def instrument(source, source_path):
    if "_srt_install(Scheduler" in source:
        raise ValueError("scheduler already has the scoped request trace hook")
    module = ast.parse(source, filename=source_path)
    classes = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler"]
    if len(classes) != 1:
        raise ValueError("expected one top-level Scheduler class")
    methods = {node.name: node for node in classes[0].body if isinstance(node, ast.FunctionDef)}
    for name, expected in REQUIRED.items():
        method = methods.get(name)
        if method is None or tuple(arg.arg for arg in method.args.args[:len(expected)]) != expected:
            raise ValueError(f"unsupported Scheduler method shape: {name}")
    queue_method = methods["_add_request_to_queue"]
    queue_hook = normal_queue_hook(queue_method)
    all_args = queue_method.args.args + queue_method.args.kwonlyargs
    retracted = "is_retracted" if any(arg.arg == "is_retracted" for arg in all_args) else "False"
    lines = source.splitlines(keepends=True)
    lines.insert(queue_hook.end_lineno, " " * queue_hook.col_offset + f"_srt_queue(self, req, {retracted})\n")
    # Replace just the worker callable at each lexical call site. The first
    # edit is in an earlier method in supported schedulers.
    worker_sites = []
    for node in ast.walk(methods["run_batch"]):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        fn = node.func
        if fn.attr not in WORKER_CALLS:
            continue
        owner = fn.value
        if not isinstance(owner, ast.Attribute) or ast.unparse(owner.value) != "self":
            raise ValueError("unsupported worker receiver in run_batch")
        if fn.lineno != fn.end_lineno:
            raise ValueError("unsupported multi-line worker callable")
        worker_sites.append((fn, owner.attr))
    if not worker_sites:
        raise ValueError("no worker calls found in run_batch")
    for fn, owner in sorted(worker_sites, key=lambda site: (site[0].lineno, site[0].col_offset), reverse=True):
        index = fn.lineno - 1 + (fn.lineno > queue_hook.end_lineno)
        line = lines[index].encode("utf-8")
        start, end = fn.col_offset, fn.end_col_offset
        hook = f'_srt_worker(self, "{owner}.{fn.attr}", '.encode() + line[start:end] + b")"
        lines[index] = (line[:start] + hook + line[end:]).decode("utf-8")
    result = "".join(lines) + (
        "\n\n# Scoped request tracing for this private Scheduler copy.\n"
        "from sglang_scheduler_trace import install as _srt_install, queue as _srt_queue, worker as _srt_worker\n"
        "_srt_install(Scheduler, globals().get('get_parallel'))\n"
    )
    compile(result, source_path, "exec")
    return result, queue_hook.end_lineno, len(worker_sites)


def parse_targets(value):
    """Return room -> (public RID, one-based output slot) for a bounded P/D run."""
    targets = {}
    rids = set()
    for slot, pair in enumerate(value.split(","), 1):
        raw, _, rid = pair.partition("=")
        if (slot > 64 or not re.fullmatch(r"[0-9]{1,19}", raw) or int(raw) >= 2**63
                or not RID_FORMAT.fullmatch(rid) or int(raw) in targets or rid in rids):
            raise ValueError(f"{TARGETS_ENV} requires 1-64 unique decimal room=RID pairs")
        targets[int(raw)] = rid, slot
        rids.add(rid)
    return targets


def target_in(batch, trace):
    if batch is not None:
        for index, req in enumerate(batch.reqs):
            if req is trace.pd_req():
                return index, req
    return None


def mode_of(batch):
    name = getattr(getattr(batch, "forward_mode", None), "name", None)
    if not isinstance(name, str) or not name.strip():
        return "unknown"
    if name in ("MIXED", "SPLIT_PREFILL"):
        return "mixed" if name == "MIXED" else "prefill"
    if name == "EXTEND":
        return "prefill"
    return name.lower()


def batch_work(batch):
    mode = mode_of(batch)
    size = len(batch.reqs)
    fields = dict(batch_size=size, mode=mode)
    if mode not in {"prefill", "mixed"}:
        return fields, None
    extend_lens = getattr(batch, "extend_lens", None)
    if not isinstance(extend_lens, (list, tuple)):
        extend_lens = None
    elif len(extend_lens) != size:
        # Filtering can change reqs while leaving old extend metadata in place.
        return fields, None
    total = getattr(batch, "extend_num_tokens", None)
    if type(total) is int and total >= 0:
        fields["scheduled_tokens"] = total
    return fields, extend_lens


class Trace:
    def __init__(self, registry, req, rid, slot):
        parallel, directory, role, clock_tag = registry.context
        self.registry = registry
        self.rid = rid
        self.role = role
        room = getattr(req, "bootstrap_room", None)
        self.bootstrap_room = room if type(room) is int else None
        stem = "scheduler" if role == "mixed" else f"scheduler-{role}"
        suffix = f"-s{slot}" if slot else ""
        self.path = directory / f"{stem}-{os.getpid()}{suffix}.jsonl"
        tag = f".{clock_tag}" if clock_tag else ""
        self.clock = f"{stem}{tag}.pid{os.getpid()}.monotonic"
        self.ranks = {name: value for name, value in (
            ("rank", getattr(parallel, "tp_rank", None)),
            ("dp_rank", getattr(parallel, "dp_rank", None)),
            ("pp_rank", getattr(parallel, "pp_rank", None)),
        ) if type(value) is int}
        self.rows = []
        self.active = False
        self.closed = False
        self.invalid = False
        self.finishing = False
        self.pending_queue = None
        self.selected = None
        self.inflight = {}
        self.worker_calls = 0
        self.step = 0
        self.missing_selection_steps = 0
        self.missing_worker_steps = 0
        self.linked_results = 0
        self.unselected_cycles = 0
        self.previous_result_end = None
        self.first_selection = None
        self.first_progress = False
        self.dropped = 0
        self.pd_stages = {}
        self.pd_terminal = None
        self.pd_req = weakref.ref(req)
        self.processing = False

    def add(self, phase, name, start, end, source, batch_scope=False, **fields):
        if self.closed:
            return
        if len(self.rows) == CAPACITY:
            self.dropped += 1
            return
        row = dict(clock=self.clock, phase=phase, name=name, source=source, **self.ranks, **fields)
        if start is not None:
            row.update(start_ns=start, end_ns=end)
        if self.role != "mixed":
            row["role"] = self.role
            if self.bootstrap_room is not None:
                row["bootstrap_room"] = self.bootstrap_room
        if batch_scope:
            row.update(scope="batch", request_ids=[self.rid])
        else:
            row.update(scope="request", request_id=self.rid)
        self.rows.append(row)

    def finish(self, status, end, **coverage):
        if self.closed:
            return
        row = dict(clock=self.clock, phase="capture.status",
                              name=status, start_ns=end, end_ns=end, source="sglang_scheduler_trace.py",
                              scope="request", request_id=self.rid, dropped_events=self.dropped,
                              pending_results=len(self.inflight), captured_steps=self.step,
                              linked_results=self.linked_results, missing_selection_steps=self.missing_selection_steps,
                              missing_worker_steps=self.missing_worker_steps, **self.ranks, **coverage)
        if self.role != "mixed":
            row.update(role=self.role, bootstrap_room=self.bootstrap_room)
        self.rows.append(row)
        self.closed = True
        self.active = False
        self.selected = None
        self.inflight.clear()
        self.registry.retire(self)

    def close_if_ready(self, end):
        if not self.finishing or self.inflight or self.processing:
            return
        incomplete = self.invalid or self.dropped or self.missing_selection_steps or self.missing_worker_steps
        status = self.pd_terminal or "target finished"
        req = self.pd_req()
        aborted = type(getattr(req, "finished_reason", None)).__name__ == "FINISH_ABORT"
        if aborted:
            incomplete = True
            status = f"{self.role} abort observed"
        coverage = {}
        if self.role != "mixed":
            phases = {row["phase"] for row in self.rows}
            missing = [key for key in PD_HOST_EVIDENCE[self.role] if f"pd.{self.role}.{key}" not in phases]
            worker_seen = "worker.forward_call" in phases
            coverage = dict(missing_role_events=missing, worker_forward_observed=worker_seen)
            incomplete = incomplete or bool(missing) or self.step != self.linked_results
            if (not worker_seen and self.role == "decode" and not incomplete
                    and "pd.decode.quick_finish" in phases):
                self.finish(f"{status}; PREBUILT quick finish without a captured worker forward",
                            end, **coverage)
                return
            incomplete = incomplete or not worker_seen
        self.finish(f"{status}; host capture {'incomplete' if incomplete else 'closed'}", end, **coverage)

    def write(self):
        temporary = self.path.with_suffix(".tmp")
        try:
            with temporary.open("x", encoding="utf-8", newline="\n") as out:
                for line in self.rows:
                    out.write(json.dumps(line, ensure_ascii=False) + "\n")
            os.replace(temporary, self.path)
        except OSError as error:
            print(f"SGLang request trace export failed: {type(error).__name__}", flush=True)
        finally:
            self.rows.clear()


class Registry:
    def __init__(self, parallel, directory, role, clock_tag, targets, legacy):
        self.context = parallel, directory, role, clock_tag
        self.pending = targets.copy()
        self.legacy = legacy
        self.single = legacy is not None
        self.active = ()
        self.current = ()
        self.latest_submission = None
        self.exports = SimpleQueue()
        threading.Thread(target=self.write, name="request-trace-writer", daemon=True).start()

    def bind(self, req):
        stats = getattr(req, "time_stats", None)
        previous = getattr(stats, "_scoped_request_trace", None)
        if stats is None:
            previous = next((trace for trace in self.active if trace.pd_req() is req), None)
        if previous is not None and previous.pd_req() is req:
            return None if previous.closed or previous.finishing else previous
        room = getattr(req, "bootstrap_room", None)
        target = self.pending.get(room) if type(room) is int else None
        if target is not None and target[0] == req.rid:
            rid, slot = self.pending.pop(room)
        elif self.legacy is not None:
            rid, room_filter = self.legacy
            if (room_filter is None and req.rid != rid) or (room_filter is not None and room != room_filter):
                return None
            self.legacy = None
            slot = None
        else:
            return None
        trace = Trace(self, req, rid, slot)
        if stats is not None:
            stats._scoped_request_trace = trace
        self.active += (trace,)
        return trace

    def retire(self, trace):
        self.active = tuple(item for item in self.active if item is not trace)
        self.exports.put(trace)

    def write(self):
        while True:
            self.exports.get().write()


def mark_queue(trace, now, is_retracted, source):
    trace.active = True
    trace.unselected_cycles = 0
    trace.pending_queue = now, bool(is_retracted)
    trace.add("queue.enter", "Target entered the scheduler wait queue", now, now,
              source, retracted=bool(is_retracted))


def queue(scheduler, req, is_retracted):
    registry = getattr(scheduler, "_scoped_request_registry", None)
    trace = registry.bind(req) if registry is not None else None
    if trace is not None:
        if registry.single:
            scheduler._scoped_request_trace = trace
        mark_queue(trace, CLOCK(), is_retracted, "Scheduler._add_request_to_queue")


def observe_pd(trace, method, key, name, now):
    if key == "bootstrap_done" and key in trace.pd_stages:
        return
    role = trace.role
    source = f"SchedulerReqTimeStats.{method}"
    trace.add(f"pd.{role}.{key}", name, now, now, source)
    interval = PD_INTERVALS[role].get(key)
    if interval is not None:
        previous, label = interval
        start = trace.pd_stages.get(previous)
        if start is not None:
            trace.add(f"pd.{role}.{previous}_to_{key}", label, start, now, source)
    trace.pd_stages[key] = now
    if key == "wait_queue":
        req = trace.pd_req() if trace.pd_req is not None else None
        mark_queue(trace, now, getattr(req, "is_retracted", False), source)
    if key == "local_terminal" and role == "prefill":
        success = "transfer_success" in trace.pd_stages
        trace.pd_terminal = "prefill transfer retired" if success else "prefill terminated before observed transfer success"
        trace.invalid = trace.invalid or not success
        trace.finishing = True
        trace.close_if_ready(now)
    elif key == "local_terminal":
        trace.pd_terminal = "decode local terminal observed"
        trace.finishing = True
        trace.close_if_ready(now)


def install_pd_markers(role):
    from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats

    def wrap(original, key, name):
        @wraps(original)
        def stamped(stats, *args, **kwargs):
            trace = getattr(stats, "_scoped_request_trace", None)
            if trace is None or trace.closed:
                return original(stats, *args, **kwargs)
            now = CLOCK()
            returned = original(stats, *args, **kwargs)
            observe_pd(trace, original.__name__, key, name, now)
            return returned
        return stamped

    for method, (key, name) in PD_MARKERS[role].items():
        original = getattr(SchedulerReqTimeStats, method)
        setattr(SchedulerReqTimeStats, method, wrap(original, key, name))

    if role == "prefill":
        transfer_metrics = SchedulerReqTimeStats.compute_and_observe_kv_transfer_metrics

        @wraps(transfer_metrics)
        def traced_metrics(stats, transfer_metric):
            measured = transfer_metrics(stats, transfer_metric)
            trace = getattr(stats, "_scoped_request_trace", None)
            if trace is not None and not trace.closed and measured:
                latency_ms = measured.get("latency_ms")
                total = getattr(transfer_metric, "transfer_total_bytes", None)
                fields = {} if type(total) is not int else {"transfer_total_bytes": total}
                if type(latency_ms) in {float, int} and math.isfinite(latency_ms) and latency_ms > 0:
                    timing_source = "backend" if transfer_metric.transfer_latency_s is not None else "queue_entry_to_completion"
                    trace.add("pd.prefill.reported_transfer", "Prefill sender native transfer metric", None, None,
                              "SchedulerReqTimeStats.compute_and_observe_kv_transfer_metrics",
                              duration_ns=round(latency_ms * 1e6), timing_source=timing_source, **fields)
            return measured

        SchedulerReqTimeStats.compute_and_observe_kv_transfer_metrics = traced_metrics
    else:
        from sglang.srt.disaggregation.decode import DecodeTransferQueue

        # The native quick-finish method calls set_completion_time internally.
        # Record entry first so the terminal row retains the short-path evidence.
        quick_finish = getattr(SchedulerReqTimeStats, "set_quick_finish_time", None)
        if quick_finish is not None:
            @wraps(quick_finish)
            def traced_quick_finish(stats, *args, **kwargs):
                trace = getattr(stats, "_scoped_request_trace", None)
                if trace is not None and trace.active and not trace.closed:
                    now = CLOCK()
                    trace.add("pd.decode.quick_finish", "Decode entered native quick finish", now, now,
                              "SchedulerReqTimeStats.set_quick_finish_time")
                return quick_finish(stats, *args, **kwargs)

            SchedulerReqTimeStats.set_quick_finish_time = traced_quick_finish

        commit = DecodeTransferQueue._commit_transfer_to_req

        @wraps(commit)
        def traced_commit(queue, decode_req):
            trace = getattr(decode_req.req.time_stats, "_scoped_request_trace", None)
            if trace is None or trace.closed:
                return commit(queue, decode_req)
            previous_wait = trace.pd_stages.get("wait_queue")
            start = CLOCK()
            returned = commit(queue, decode_req)
            end = CLOCK()
            wait = trace.pd_stages.get("wait_queue")
            if wait is not None and wait != previous_wait:
                source = "DecodeTransferQueue._commit_transfer_to_req"
                trace.add("pd.decode.kv_commit_call", "Successful Decode KV metadata commit host call", start, end,
                          source)
                trace.add("pd.decode.imported_output", "Output IDs present after local KV commit", end, end,
                          source, output_tokens=len(decode_req.req.output_ids))
                entry = trace.pd_stages.pop("transfer_entry", None)
                if entry is not None:
                    trace.add("pd.decode.transfer_entry_to_wait_queue",
                              "Decode transfer queue entry to local KV commit and wait-queue entry",
                              entry, wait, source)
            return returned

        DecodeTransferQueue._commit_transfer_to_req = traced_commit


def worker(scheduler, source, invoke):
    registry = getattr(scheduler, "_scoped_request_registry", None)
    if registry is None or not registry.current:
        return invoke
    current = registry.current

    def measured(*args, **kwargs):
        start = CLOCK()
        result = invoke(*args, **kwargs)
        end = CLOCK()
        for trace, fields in current:
            trace.worker_calls += 1
            trace.add("worker.forward_call", "Worker forward-call host wall time", start, end,
                      f"Scheduler.run_batch/{source}", batch_scope=True, **fields)
        return result

    return measured


def probe_previous_decode_copy(scheduler, registry):
    queue = getattr(scheduler, "result_queue", None)
    if not queue:
        return None
    _, result = queue[0]
    if not any(
        inflight is not None and inflight[3].get("mode") == "decode"
        for inflight in (trace.inflight.get(id(result)) for trace in registry.active)
    ):
        return None
    event = getattr(result, "copy_done", None)
    started = CLOCK()
    try:
        ready = getattr(event, "query", None)
        if not callable(ready):
            status = "unsupported"
        elif not getattr(event, "npu_event", None):
            status = "unrecorded"
        else:
            value = ready()
            status = ("ready" if value else "pending") if type(value) is bool else "unsupported"
    except (AttributeError, RuntimeError, TypeError):
        status = "query_error"
    finished = CLOCK()
    return result, started, finished, status


def install(cls, get_parallel=None):
    rid = os.environ.get(RID_ENV)
    target_spec = os.environ.get(TARGETS_ENV)
    if not (rid or target_spec):
        return
    if target_spec and (rid or os.environ.get(ROOM_ENV) is not None):
        raise ValueError(f"configure either {TARGETS_ENV} or the single-target variables")
    if rid and not RID_FORMAT.fullmatch(rid):
        raise ValueError(f"invalid {RID_ENV}")
    output = os.environ.get(DIR_ENV)
    if not output or not Path(output).is_dir():
        raise ValueError(f"{DIR_ENV} must be an existing private directory")
    directory = Path(output).resolve()
    role = os.environ.get(ROLE_ENV, "mixed")
    if role not in {"mixed", "prefill", "decode"}:
        raise ValueError(f"{ROLE_ENV} must be mixed, prefill or decode")
    if target_spec and role == "mixed":
        raise ValueError(f"{TARGETS_ENV} requires prefill or decode")
    targets = parse_targets(target_spec) if target_spec else {}
    raw_room = os.environ.get(ROOM_ENV)
    room_filter = None
    if raw_room is not None:
        if role == "mixed" or not raw_room.isascii() or not raw_room.isdecimal() or len(raw_room) > 20:
            raise ValueError(f"{ROOM_ENV} requires a decimal room for prefill or decode")
        room_filter = int(raw_room)
    clock_tag = os.environ.get(CLOCK_TAG_ENV, "")
    if clock_tag and not RID_FORMAT.fullmatch(clock_tag):
        raise ValueError(f"invalid {CLOCK_TAG_ENV}")
    select_name = PD_SELECT.get(role, "get_next_batch_to_run")
    init = cls.__init__
    enqueue = cls._add_request_to_queue
    select = getattr(cls, select_name)
    run = cls.run_batch
    process = cls.process_batch_result
    if role != "mixed":
        install_pd_markers(role)

    @wraps(init)
    def traced_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        mode = getattr(getattr(self, "disaggregation_mode", None), "name", "NULL")
        actual_role = "mixed" if mode == "NULL" else mode.lower()
        if role != actual_role:
            raise ValueError(f"{ROLE_ENV}={role} does not match scheduler mode {actual_role}")
        parallel = get_parallel() if callable(get_parallel) else self
        self._scoped_request_registry = Registry(parallel, directory, role, clock_tag, targets,
                                                 (rid, room_filter) if rid else None)

    @wraps(enqueue)
    def traced_enqueue(self, req, *args, **kwargs):
        registry = getattr(self, "_scoped_request_registry", None)
        if registry is not None:
            trace = registry.bind(req)
            if trace is not None:
                if registry.single:
                    self._scoped_request_trace = trace
                trace.active = True
        return enqueue(self, req, *args, **kwargs)

    @wraps(select)
    def traced_select(self, *args, **kwargs):
        registry = getattr(self, "_scoped_request_registry", None)
        if registry is None or not registry.active:
            return select(self, *args, **kwargs)
        start = CLOCK()
        plan = select(self, *args, **kwargs)
        end = CLOCK()
        batch = getattr(plan, "batch_to_run", plan)
        selected = None
        for trace in registry.active:
            if not trace.finishing:
                if target_in(batch, trace):
                    if selected is None:
                        # The same ScheduleBatch can still be changed before dispatch.
                        selected_fields, _ = batch_work(batch)
                        selected = batch, start, end, selected_fields
                    trace.selected = selected
                else:
                    trace.selected = None
                    trace.unselected_cycles += 1
        return plan

    def begin_run(trace, batch, match):
        index, req = match
        trace.step += 1
        fields, extend_lens = batch_work(batch)
        fields["step"] = trace.step
        selected = trace.selected
        trace.selected = None
        select_end = None
        if selected is not None and selected[0] is batch:
            _, select_start, select_end, selected_fields = selected
            if trace.step == 1:
                trace.first_selection = select_end
            trace.add("scheduler.select", "Batch selection host wall time", select_start, select_end,
                      f"Scheduler.{select_name}", batch_scope=True, step=trace.step, **selected_fields)
            queue_fields = dict(step=trace.step, batch_size=selected_fields["batch_size"], mode=selected_fields["mode"])
            if trace.pending_queue is not None:
                queued, retracted = trace.pending_queue
                phase = "queue.reentry" if retracted else "queue.initial"
                trace.add(phase, "Queue admission to selection", queued, select_end,
                          f"queue.enter -> Scheduler.{select_name}",
                          unselected_cycles=trace.unselected_cycles, **queue_fields)
                trace.pending_queue = None
            if trace.previous_result_end is not None:
                previous_end, previous_step = trace.previous_result_end
                if previous_end <= select_end:
                    trace.add("scheduler.between_steps", "Latest recovered target result to selection",
                              previous_end, select_end, f"Scheduler.process_batch_result -> {select_name}",
                              prior_result_step=previous_step, unselected_cycles=trace.unselected_cycles, **queue_fields)
        else:
            trace.missing_selection_steps += 1
        trace.unselected_cycles = 0
        if extend_lens is not None:
            count = extend_lens[index]
            # A MIXED batch appends running decode rows to extend_lens with 1.
            # convert_decode_to_extend also sets decoding_reqs for an EXTEND batch.
            decode_members = getattr(batch, "decoding_reqs", None)
            is_decode_row = decode_members is not None and any(member is req for member in decode_members)
            if (type(count) is int and count >= 0 and not is_decode_row
                    and (fields["mode"] != "mixed" or decode_members is not None)):
                now = CLOCK()
                trace.add("scheduler.target_work", "Target extend input tokens", now, now,
                          "ScheduleBatch.extend_lens", **dict(fields, scheduled_tokens=count))
        return trace, req, fields, select_end, trace.worker_calls

    def end_run(scheduler, batch, result, start, end, state):
        trace, req, fields, select_end, worker_calls_before = state
        mode = fields["mode"]
        if trace.worker_calls == worker_calls_before and mode != "prebuilt":
            trace.missing_worker_steps += 1
        graph = getattr(result, "can_run_cuda_graph", None)
        if type(graph) is bool:
            fields = dict(fields, graph_flag=graph)
        native_step = getattr(batch, "forward_iter", getattr(scheduler, "forward_ct", None))
        if type(native_step) is int:
            fields = dict(fields, scheduler_step=native_step)
        if select_end is not None:
            trace.add("scheduler.dispatch_gap", "Selection return to run_batch entry", select_end, start,
                      f"Scheduler.{select_name} -> run_batch", batch_scope=True, **fields)
        trace.add("scheduler.run_batch", "Scheduler run_batch host wall time", start, end,
                  "Scheduler.run_batch", batch_scope=True, **fields)
        # SGLang may copy the ScheduleBatch for overlap; both loops deliver
        # the original result object. Keeping the reference prevents ID reuse.
        result_key = id(result)
        if result_key in trace.inflight:
            trace.finish("incomplete result linkage: repeated in-flight result", end)
        else:
            trace.inflight[result_key] = result, req, end, fields

    @wraps(run)
    def traced_run(self, batch, *args, **kwargs):
        registry = getattr(self, "_scoped_request_registry", None)
        if registry is None or not registry.active:
            return run(self, batch, *args, **kwargs)
        states = []
        for trace in registry.active:
            match = None if trace.finishing else target_in(batch, trace)
            if match is not None:
                if len(trace.inflight) >= MAX_INFLIGHT:
                    trace.finish("incomplete result linkage: in-flight limit reached", CLOCK())
                else:
                    states.append(begin_run(trace, batch, match))
        outer = registry.current
        registry.current = tuple((trace, fields) for trace, _, fields, _, _ in states)
        try:
            if not states and role != "mixed":
                return run(self, batch, *args, **kwargs)
            readiness = probe_previous_decode_copy(self, registry) if role == "mixed" else None
            start = CLOCK()
            result = run(self, batch, *args, **kwargs)
            end = CLOCK()
        finally:
            registry.current = outer
        if role == "mixed":
            native_step = getattr(batch, "forward_iter", getattr(self, "forward_ct", None))
            global_extend = getattr(batch, "is_extend_in_batch", None)
            registry.latest_submission = start, end, native_step, mode_of(batch), global_extend, readiness
        for state in states:
            end_run(self, batch, result, start, end, state)
        return result

    def end_process(trace, inflight, before, start, end, following):
        _, req, dispatch_end, fields = inflight
        trace.previous_result_end = end, fields["step"]
        observation = {}
        if following is not None:
            submission_start, submission_end, native_step, mode, global_extend, readiness = following
            if dispatch_end <= submission_start <= submission_end <= start:
                observation = dict(following_batch_mode=mode,
                                   following_batch_host_ns=submission_end - submission_start)
                if type(native_step) is int:
                    observation["following_scheduler_step"] = native_step
                if type(global_extend) is bool:
                    observation["following_global_extend"] = global_extend
                if readiness is not None:
                    measured_result, probe_start, probe_end, status = readiness
                    if measured_result is inflight[0] and dispatch_end <= probe_start <= probe_end <= submission_start:
                        observation["copy_status_before_following"] = status
                        observation["copy_query_ns"] = probe_end - probe_start
        trace.add("scheduler.result_wait", "run_batch return to result processing entry",
                  dispatch_end, start, "Scheduler.run_batch -> process_batch_result", batch_scope=True,
                  **fields, **observation)
        trace.add("scheduler.process_batch_result", "Result processing host wall time", start, end,
                  "Scheduler.process_batch_result", batch_scope=True, **fields)
        output_tokens = len(req.output_ids)
        if before != output_tokens:
            trace.add("scheduler.output_progress", "Target output token count after result processing", end, end,
                      "Scheduler.process_batch_result/Req.output_ids", step=fields["step"], mode=fields["mode"],
                      output_tokens=output_tokens, output_tokens_delta=output_tokens - before)
            if output_tokens > before and not trace.first_progress and trace.first_selection is not None:
                trace.first_progress = True
                trace.add("scheduler.first_output_progress", "First selection to first observed output-ID growth",
                          trace.first_selection, end, f"Scheduler.{select_name} -> process_batch_result",
                          step=fields["step"], output_tokens=output_tokens)
        if role != "prefill" and req.finished():
            trace.finishing = True
        trace.close_if_ready(end)

    @wraps(process)
    def traced_process(self, batch, result, *args, **kwargs):
        registry = getattr(self, "_scoped_request_registry", None)
        if registry is None or not registry.active:
            return process(self, batch, result, *args, **kwargs)
        states = []
        for trace in registry.active:
            inflight = trace.inflight.get(id(result))
            matched = target_in(batch, trace) is not None
            if inflight is None:
                if matched and not trace.finishing:
                    trace.finish("incomplete result linkage: target batch returned an unrecognized result", CLOCK())
                continue
            if not matched:
                trace.finish("incomplete result linkage: result batch lacks target membership", CLOCK())
                continue
            del trace.inflight[id(result)]
            trace.linked_results += 1
            states.append((trace, inflight, len(inflight[1].output_ids), trace.processing))
            trace.processing = True
        if not states:
            return process(self, batch, result, *args, **kwargs)
        following = registry.latest_submission
        start = CLOCK()
        try:
            returned = process(self, batch, result, *args, **kwargs)
        finally:
            end = CLOCK()
            for trace, _, _, outer in states:
                trace.processing = outer
        for trace, inflight, before, _ in states:
            end_process(trace, inflight, before, start, end, following)
        return returned

    if role == "prefill":
        send_kv = cls.send_kv_chunk
        transfer = cls.process_disagg_prefill_transfer_queue

        @wraps(send_kv)
        def traced_send_kv(self, req, *args, **kwargs):
            trace = getattr(req.time_stats, "_scoped_request_trace", None)
            if trace is None or trace.closed or trace.pd_req() is not req:
                return send_kv(self, req, *args, **kwargs)
            start = CLOCK()
            returned = send_kv(self, req, *args, **kwargs)
            end = CLOCK()
            last_chunk = kwargs.get("last_chunk", args[0] if args else False)
            trace.add("pd.prefill.kv_send_call", "Prefill send_kv_chunk host call", start, end,
                      "Scheduler.send_kv_chunk", last_chunk=bool(last_chunk))
            return returned

        cls.send_kv_chunk = traced_send_kv

        @wraps(transfer)
        def traced_transfer(self, *args, **kwargs):
            registry = getattr(self, "_scoped_request_registry", None)
            if registry is None or not registry.active:
                return transfer(self, *args, **kwargs)
            states = [(trace, trace.processing) for trace in registry.active]
            for trace, _ in states:
                trace.processing = True
            try:
                result = transfer(self, *args, **kwargs)
            finally:
                for trace, outer in states:
                    trace.processing = outer
            for trace, _ in states:
                if trace.finishing:
                    trace.close_if_ready(CLOCK())
            return result

        cls.process_disagg_prefill_transfer_queue = traced_transfer

    if role != "mixed":
        cls._add_request_to_queue = traced_enqueue
    cls.__init__ = traced_init
    setattr(cls, select_name, traced_select)
    cls.run_batch = traced_run
    cls.process_batch_result = traced_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="scheduler.py loaded by the target version")
    parser.add_argument("output", type=Path, help="new scheduler.py path in a private overlay")
    args = parser.parse_args()
    try:
        data = args.source.read_bytes()
        transformed, queue_line, worker_count = instrument(data.decode("utf-8"), str(args.source))
        with args.output.open("x", encoding="utf-8", newline="") as output:
            output.write(transformed)
    except (OSError, ValueError, SyntaxError) as err:
        parser.exit(2, f"instrumentation failed: {err}\n")
    print(json.dumps(dict(scheduler_sha256=hashlib.sha256(data).hexdigest(),
                          instrumented_sha256=hashlib.sha256(transformed.encode("utf-8")).hexdigest(),
                          queue_source_line=queue_line, worker_call_sites=worker_count)))


if __name__ == "__main__":
    main()
