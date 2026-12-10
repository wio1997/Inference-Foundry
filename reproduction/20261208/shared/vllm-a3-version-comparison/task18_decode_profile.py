"""Capture one vLLM 0.34 long-context Decode worker step and its sample call."""

from functools import wraps
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns


PROFILE = 131072


def select(out):
    work = out.num_scheduled_tokens
    if len(work) != 4 or any(tokens < 2 or tokens > 5 for tokens in work.values()):
        return None
    if out.scheduled_new_reqs or out.total_num_scheduled_tokens != sum(work.values()):
        return None
    cached = out.scheduled_cached_reqs
    if len(cached.req_ids) != len(cached.num_computed_tokens):
        return None
    offsets = dict(zip(cached.req_ids, cached.num_computed_tokens))
    proposals = out.scheduled_spec_decode_tokens
    if any(offsets.get(req, 0) < PROFILE + 32 or len(proposals.get(req, ())) != count - 1
           for req, count in work.items()):
        return None
    return {
        "local_running_requests": len(work),
        "computed_token_offsets": [offsets[req] for req in work],
        "scheduled_tokens_per_request": list(work.values()),
        "draft_proposals_per_request": [len(proposals[req]) for req in work],
    }


def install(worker_class):
    root = os.environ.get("TASK18_VLLM_DECODE_PROFILE_DIR")
    if root is None:
        return
    profile_device = int(os.environ["TASK18_VLLM_DECODE_PROFILE_DEVICE"])
    execute = worker_class.execute_model
    sample = worker_class.sample_tokens

    def write(state):
        path = state["output"] / "member.json"
        value = {key: item for key, item in state.items() if key not in {"profiler", "torch", "output"}}
        try:
            path.write_text(json.dumps(value, indent=2) + "\n")
        except OSError as exc:
            print(f"TASK18 decode profile could not write its receipt: {exc}", file=sys.stderr, flush=True)

    def stop(worker, state, result):
        worker._task18_decode_profile_state = None
        state["status"] = result
        try:
            state["profiler"].stop()
        except Exception as exc:
            state["stop_error"] = type(exc).__name__
        write(state)

    @wraps(execute)
    def traced_execute(worker, scheduler_output, *args, **kwargs):
        state = getattr(worker, "_task18_decode_profile_state", None)
        if state is not None:
            stop(worker, state, "another execute began before the sample call")
        if worker.device.index != profile_device or getattr(worker, "_task18_decode_profile_attempted", False):
            return execute(worker, scheduler_output, *args, **kwargs)
        candidate = select(scheduler_output)
        if candidate is None:
            return execute(worker, scheduler_output, *args, **kwargs)
        worker._task18_decode_profile_attempted = True
        output = Path(root) / f"device{profile_device}"
        try:
            output.mkdir(exist_ok=False)
        except OSError as exc:
            print(f"TASK18 decode profile could not create its output: {exc}", file=sys.stderr, flush=True)
            return execute(worker, scheduler_output, *args, **kwargs)
        state = {**candidate, "output": output, "pid": os.getpid(),
                 "worker_rank": worker.rank, "device_id": profile_device}
        profiler = None
        try:
            import torch
            import torch_npu
            backend = torch_npu.profiler
            profiler = backend.profile(
                activities=[backend.ProfilerActivity.CPU, backend.ProfilerActivity.NPU],
                record_shapes=False, profile_memory=False, with_stack=False,
                on_trace_ready=backend.tensorboard_trace_handler(str(output), analyse_flag=False),
                experimental_config=backend._ExperimentalConfig(
                    profiler_level=backend.ProfilerLevel.Level1, export_type=backend.ExportType.Text,
                ),
            )
            profiler.start()
        except Exception as exc:
            state["status"] = "profiler start failed"
            state["start_error"] = type(exc).__name__
            if profiler is not None:
                try:
                    profiler.stop()
                except Exception as stop_exc:
                    state["stop_error"] = type(stop_exc).__name__
            write(state)
            return execute(worker, scheduler_output, *args, **kwargs)
        state.update(profiler=profiler, torch=torch, execute_start_ns=monotonic_ns())
        worker._task18_decode_profile_state = state
        try:
            with torch.profiler.record_function("TASK18_vllm128_execute_model"):
                return execute(worker, scheduler_output, *args, **kwargs)
        except BaseException:
            stop(worker, state, "execute raised")
            raise
        finally:
            state["execute_end_ns"] = monotonic_ns()

    @wraps(sample)
    def traced_sample(worker, grammar_output, *args, **kwargs):
        state = getattr(worker, "_task18_decode_profile_state", None)
        if state is None:
            return sample(worker, grammar_output, *args, **kwargs)
        result = "sample raised"
        state["sample_start_ns"] = monotonic_ns()
        try:
            with state["torch"].profiler.record_function("TASK18_vllm128_sample_tokens"):
                output = sample(worker, grammar_output, *args, **kwargs)
            result = "paired execute and sample captured"
            return output
        finally:
            state["sample_end_ns"] = monotonic_ns()
            stop(worker, state, result)

    worker_class.execute_model = traced_execute
    worker_class.sample_tokens = traced_sample
