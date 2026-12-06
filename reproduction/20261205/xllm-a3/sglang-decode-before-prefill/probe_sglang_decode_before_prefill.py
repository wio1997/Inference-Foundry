"""Check the actual SGLang overlap loop's publication and launch ordering."""

import ast
from collections import deque
from enum import Enum
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Deque, Optional, Tuple, Union


class Mode(Enum):
    DECODE = 1
    EXTEND = 2
    IDLE = 3
    MIXED = 4

    def is_decode(self):
        return self is Mode.DECODE


def load_loop(path, enabled, pipeline_size):
    wanted = {"event_loop_overlap", "can_publish_decode_before_prefill"}
    cls = next(node for node in ast.parse(path.read_bytes()).body if isinstance(node, ast.ClassDef)
               and any(isinstance(child, ast.FunctionDef) and child.name == "event_loop_overlap"
                       for child in node.body))
    nodes = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    for node in nodes:
        node.decorator_list.clear()
    scope = dict(Deque=Deque, Tuple=Tuple, Union=Union, Optional=Optional, deque=deque,
                 ScheduleBatch=object, GenerationBatchResult=object, EmbeddingBatchResult=object,
                 os=SimpleNamespace(environ={"SGLANG_PUBLISH_DECODE_BEFORE_PREFILL": str(int(enabled))}),
                 ForwardMode=Mode, DisaggregationMode=SimpleNamespace(NULL=0), CheckPhase=SimpleNamespace(BUSY=0),
                 get_parallel=lambda: SimpleNamespace(pp_size=pipeline_size),
                 logger=SimpleNamespace(info=lambda msg: None))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


class Batch:
    def __init__(self, name, mode, extend, requests):
        self.name = name
        self.forward_mode = mode
        self.is_extend_in_batch = extend
        self.reqs = [SimpleNamespace(rid=req) for req in requests]

    def copy(self):
        return self


def exercise(source, *, enabled=True, first_mode=Mode.DECODE, next_mode=Mode.EXTEND,
             shared_request=False, global_extend=True, unified_memory=False, pipeline_size=1,
             disaggregation=0, mlp_sync=True, use_original_early_path=False):
    old = Batch("old", first_mode, False, ["first"])
    pending = [] if next_mode is Mode.IDLE else ["first" if shared_request else "next"]
    upcoming = Batch("next", next_mode, global_extend, pending)
    plans = iter((old, upcoming, None))
    observed = []
    processed = []
    frame = SimpleNamespace(gracefully_exit=False, pause_state=SimpleNamespace(paused=False),
                            last_batch=None, running_batch=None, require_mlp_sync=mlp_sync,
                            disaggregation_mode=disaggregation, enable_unified_memory=unified_memory,
                            is_generation=True)
    functions = load_loop(source, enabled, pipeline_size)
    frame.can_publish_decode_before_prefill = lambda last, batch: functions["can_publish_decode_before_prefill"](
        frame, last, batch
    )
    frame.increment_scheduler_iterations = lambda: None
    frame.ingest_requests = lambda: None
    frame.should_process_last_batch_early = lambda batch: use_original_early_path and batch is old
    frame.token_to_kv_pool_allocator = SimpleNamespace(flush_opportunistic=lambda: None)

    def next_plan(**kwargs):
        batch = next(plans)
        observed.append("prepared_" + (batch.name if batch else "idle"))
        return SimpleNamespace(batch_to_run=batch, running_batch=None)

    def launch(batch):
        observed.append("launched_" + batch.name)
        return batch.name

    def publish(batch, result):
        assert result == batch.name
        processed.append(result)
        observed.append("published_" + batch.name)

    def check(phase, batch):
        if batch is None:
            frame.gracefully_exit = True

    frame.get_next_batch_to_run = next_plan
    frame.run_batch = launch
    frame.process_batch_result = publish
    frame._apply_war_barrier = lambda: observed.append("war_fence")
    frame.on_idle = lambda: None
    frame.launch_batch_sample_if_needed = lambda result, batch: None
    frame.invariant_checker = SimpleNamespace(run=check)
    functions["event_loop_overlap"](frame)
    assert processed == ["old", "next"], observed
    assert not frame.result_queue and frame.last_batch is None
    return observed


if __name__ == "__main__":
    source = Path(sys.argv[1])
    for kwargs in ({}, {"next_mode": Mode.IDLE}):
        order = exercise(source, **kwargs)
        assert order.index("prepared_next") < order.index("published_old") < order.index("launched_next")
    for kwargs in (
        {"enabled": False}, {"first_mode": Mode.EXTEND}, {"next_mode": Mode.DECODE},
        {"next_mode": Mode.MIXED}, {"shared_request": True}, {"global_extend": False},
        {"unified_memory": True}, {"pipeline_size": 2}, {"disaggregation": 1}, {"mlp_sync": False},
    ):
        order = exercise(source, **kwargs)
        assert order.index("launched_next") < order.index("published_old"), (kwargs, order)
    order = exercise(source, use_original_early_path=True)
    assert order.index("published_old") < order.index("prepared_next")
    print("13 scheduler overlap cases passed")
