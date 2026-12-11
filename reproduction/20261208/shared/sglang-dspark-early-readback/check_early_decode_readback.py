"""Exercise the generated readback selection and the shadow comparison on CPU."""

import argparse
import ast
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import time
from types import SimpleNamespace


def fixture(scheduler, worker):
    wanted = {"_task18_decode_output_names", "_copy_result_to_cpu", "process_batch_result"}
    methods = [node for node in ast.walk(ast.parse(scheduler))
               if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {method.name for method in methods} == wanted
    for method in methods:
        method.decorator_list.clear()
    ns = SimpleNamespace
    scope = {"partial": partial, "get_parallel": lambda: ns(tp_rank=0),
             "logger": ns(info=lambda *args: None), "flush_trace_batch": lambda *args: None,
             "torch": ns(equal=lambda a, b: a.value == b.value), "time": time}
    exec("from __future__ import annotations\n" + "\n".join(ast.unparse(node) for node in methods), scope)
    copy_result = scope["_copy_result_to_cpu"]
    process_result = scope["process_batch_result"]
    names = scope["_task18_decode_output_names"]()
    calls = []
    native_event = ns(synchronize=lambda: calls.append("sync"))
    early_event = object()
    fields = tuple(ns(dtype="integer", shape=(1,), value=value) for value in range(3)) + (None,)
    extras = ("forward_auxiliary_output", "routed_experts_output", "indexer_topk_output",
              "kv_weight_version_record", "expert_distribution_metrics")
    result = ns(**dict.fromkeys(extras), logits_output=ns(auxiliary_device_output=None, sampling_mask_output=None),
                copy_done=native_event, _task18_decode_readback=(early_event, fields),
                copy_to_cpu=lambda **kw: calls.append("native"))
    batch = ns(forward_iter=3, return_logprob=False, return_hidden_states=False, reqs=[],
               forward_mode=ns(is_decode=lambda: True, is_extend=lambda: False))
    scheduler_fixture = ns(
        _task18_decode_readback_mode="early", _task18_decode_readback_steps=0,
        _task18_decode_output_names=lambda: names, copy_stream_ctx=nullcontext(), forward_stream=object(),
        copy_stream=ns(wait_stream=lambda *args: calls.append("wait")), enable_async_d2h_copy=False,
    )
    copy_result(scheduler_fixture, result, batch)
    assert calls == [] and result.copy_done is early_event
    assert all(getattr(result, name) is value for name, value in zip(names, fields, strict=True))

    result.routed_experts_output = object()
    result.copy_done = native_event
    copy_result(scheduler_fixture, result, batch)
    assert calls == ["wait", "native"] and result.copy_done is native_event

    scheduler_fixture._task18_decode_readback_mode = "shadow"
    copy_result(scheduler_fixture, result, batch)
    assert calls[-2:] == ["wait", "native"]
    scheduler_fixture.deferred_responses = ns(stream_released=lambda: None)
    scheduler_fixture.publish_load_snapshot = lambda **kw: None
    scheduler_fixture.load_publisher = ns(publish_load_stat=lambda *args, **kw: None)
    scheduler_fixture.load_inquirer = ns(get_loads=None)
    scheduler_fixture.batch_result_processor = ns(process_batch_result_decode=lambda *args: calls.append("decode"))
    scheduler_fixture._on_step_processed = lambda *args: None
    scheduler_fixture.tree_cache = ns(flush_pending_backups=lambda: None)
    scheduler_fixture._record_step_counters = lambda *args: None
    scheduler_fixture.metrics_reporter = ns(log_batch_result_stats=lambda *args: None, update_device_timer=lambda: None)
    scheduler_fixture.enable_fpm = False
    scheduler_fixture._maybe_clear_mm_inputs = lambda *args: None
    scheduler_fixture.maybe_send_health_check_signal = lambda: None
    process_result(scheduler_fixture, batch, result)
    assert calls[-2:] == ["sync", "decode"]
    result.next_token_ids = ns(dtype="integer", shape=(1,), value=-1)
    try:
        process_result(scheduler_fixture, batch, result)
    except RuntimeError as exc:
        assert "next_token_ids" in str(exc)
    else:
        raise AssertionError("Shadow comparison accepted an overwritten output")
    assert calls[-1] == "sync"

    start = worker.index("    def _forward_decode(")
    decode = worker[start:worker.index("    def _force_watermark(", start)]
    assert decode.index("early_readback = on_accepted_output(fields)") < decode.index(
        "self._commit_target_mamba_states_after_verify(") < decode.index("result = GenerationBatchResult(")
    assert scheduler.index("self._relay_forward_payload(\n                                batch") < scheduler.index(
        "self._copy_result_to_cpu(batch_result, batch)")
    assert scheduler.index("self.forward_stream.wait_event(lease)") < scheduler.index(
        "batch_result = self.model_worker.forward_batch_generation(")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    fixture(args.scheduler.read_text(), args.worker.read_text())
    print("early install, auxiliary fallback, shadow equality, overwrite rejection and source order passed")
