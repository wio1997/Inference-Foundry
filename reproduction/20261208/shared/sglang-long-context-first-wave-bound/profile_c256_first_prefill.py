"""Capture one full local prefill chunk while all attention DPs prefill."""

import json
from pathlib import Path
from time import monotonic_ns, time_ns


OUTPUT = Path("/task/c256-first-prefill")


def geometry(scheduler, batch):
    if (
        getattr(scheduler, "_task18_c256_first_prefill_done", False)
        or batch.forward_mode.name != "EXTEND"
        or batch.extend_num_tokens != 8192
        or len(batch.reqs) != 1
        or scheduler.running_batch.reqs
    ):
        return None
    request, = batch.reqs
    if len(request.origin_input_ids) != 262144 or request.output_ids or len(batch.prefix_lens) != 1:
        return None
    prefix, = batch.prefix_lens
    if prefix not in (131072, 139264, 147456):
        return None
    global_tokens = batch.global_num_tokens
    if not global_tokens or len(global_tokens) not in (4, 16) or any(n != 8192 for n in global_tokens):
        return None
    return {"native_step": batch.forward_iter, "local_query_rows": batch.extend_num_tokens,
            "request_input_tokens": len(request.origin_input_ids), "input_prefix_tokens": prefix,
            "global_num_tokens": list(global_tokens), "locally_running_requests": 0}


def forward(scheduler, batch, worker, kwargs):
    selected = geometry(scheduler, batch)
    if selected is None:
        return worker(batch, **kwargs)
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.tp_rank != 4 or parallel.attn_dp_rank != 1 or parallel.attn_tp_rank != 0:
        return worker(batch, **kwargs)
    scheduler._task18_c256_first_prefill_done = True
    selected.update(tp_rank=4, attn_dp_rank=1, profiler_stopped=False, marker_closed=False)
    return capture(selected, worker, batch, kwargs)


def capture(receipt, worker, batch, kwargs):
    import torch
    import torch_npu

    config = torch_npu.profiler
    trace = OUTPUT / "TP4"
    trace.mkdir(mode=0o700)
    marker = f"Task18_c256_first_prefill/TP4/step{receipt['native_step']}"
    receipt["marker"] = marker
    profiler = config.profile(
        activities=[config.ProfilerActivity.CPU, config.ProfilerActivity.NPU],
        record_shapes=False, profile_memory=False, with_stack=False,
        on_trace_ready=config.tensorboard_trace_handler(str(trace), analyse_flag=False),
        experimental_config=config._ExperimentalConfig(profiler_level=config.ProfilerLevel.Level1,
                                                       export_type=config.ExportType.Text),
    )
    with (OUTPUT / "TP4-receipt.json").open("x") as record:
        try:
            profiler.start()
        except Exception as exc:
            receipt["profiler_start_error"] = type(exc).__name__
            json.dump(receipt, record, indent=2)
            return worker(batch, **kwargs)
        try:
            with torch.profiler.record_function(marker):
                receipt["start_wall_ns"] = time_ns()
                receipt["start_monotonic_ns"] = monotonic_ns()
                output = worker(batch, **kwargs)
                receipt["end_monotonic_ns"] = monotonic_ns()
                receipt["end_wall_ns"] = time_ns()
            receipt["marker_closed"] = True
            return output
        finally:
            try:
                profiler.stop()
                receipt["profiler_stopped"] = True
            finally:
                json.dump(receipt, record, indent=2)
                record.write("\n")
