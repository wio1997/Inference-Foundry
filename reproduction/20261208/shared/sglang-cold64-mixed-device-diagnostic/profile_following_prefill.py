"""Capture one local Prefill and one local Idle worker in a global Extend."""

import json
from time import monotonic_ns

MODES = {"prefill": 8192, "idle": 0}


def target(registry, previous, batch):
    mode_name = getattr(getattr(batch, "forward_mode", None), "name", "")
    mode = {"EXTEND": "prefill", "IDLE": "idle"}.get(mode_name)
    tokens = getattr(batch, "extend_num_tokens", 0)
    if mode not in MODES or tokens != MODES[mode] or getattr(batch, "is_extend_in_batch", None) is not True:
        return None
    for trace in registry.active:
        linked = trace.inflight.get(id(previous))
        rank = trace.ranks.get("rank")
        dp = trace.ranks.get("dp_rank")
        if linked is None or type(dp) is not int or rank != 4 * dp:
            continue
        req = trace.pd_req()
        if req is None or len(req.output_ids) < 256:
            continue
        step = linked[3]
        old = step.get("scheduler_step")
        if step.get("mode") == "decode" and step["step"] >= 5 and type(old) is int:
            native = getattr(batch, "forward_iter", None)
            if type(native) is int and native == old + 1:
                return trace, mode, tokens, step["step"], old, native
    return None


def capture(scheduler, selected, invoke, args, kwargs):
    if selected is None:
        return invoke(*args, **kwargs)
    trace, mode, tokens, step, old, native = selected
    attempted = getattr(scheduler, "_following_device_profile_attempts", None)
    if attempted is None:
        attempted = scheduler._following_device_profile_attempts = set()
    if mode in attempted:
        return invoke(*args, **kwargs)
    attempted.add(mode)
    rank, dp = trace.ranks["rank"], trace.ranks["dp_rank"]
    marker = f"Following_extend/{trace.rid}/TP{rank}/{mode}/previous{old}/next{native}"
    directory = trace.path.parent / f"following-device-{mode}-TP{rank}"
    status = {
        "marker": marker, "related_previous_request": trace.rid,
        "previous_request_step": step, "previous_native_step": old, "following_native_step": native,
        "mode": mode, "global_extend": True, "local_tokens": tokens,
        "rank": rank, "dp_rank": dp, "clock": trace.clock,
    }
    profiler = None

    def write_status():
        with directory.with_suffix(".json").open("x") as receipt:
            json.dump(status, receipt, indent=2)
            receipt.write("\n")

    try:
        import torch
        import torch_npu
        config = torch_npu.profiler
        directory.mkdir(mode=0o700)
        profiler = config.profile(
            activities=[config.ProfilerActivity.CPU, config.ProfilerActivity.NPU],
            record_shapes=False, profile_memory=False, with_stack=False,
            on_trace_ready=config.tensorboard_trace_handler(str(directory), analyse_flag=False),
            experimental_config=config._ExperimentalConfig(profiler_level=config.ProfilerLevel.Level1,
                                                           export_type=config.ExportType.Text),
        )
        profiler.start()
    except Exception as exc:
        status["profiler_start_error"] = type(exc).__name__
        if profiler is not None:
            try:
                profiler.stop()
            except Exception:
                pass
        try:
            write_status()
        except OSError:
            pass
        return invoke(*args, **kwargs)

    mark = None
    try:
        mark = torch.profiler.record_function(marker)
        mark.__enter__()
    except Exception:
        mark = None
    status["host_start_ns"] = monotonic_ns()
    try:
        return invoke(*args, **kwargs)
    finally:
        status["host_end_ns"] = monotonic_ns()
        status["marker_closed"] = False
        if mark is not None:
            try:
                mark.__exit__(None, None, None)
                status["marker_closed"] = True
            except Exception:
                pass
        try:
            profiler.stop()
            status["profiler_stopped"] = True
        except Exception as exc:
            status["profiler_stop_error"] = type(exc).__name__
        try:
            write_status()
        except OSError:
            pass
