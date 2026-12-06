"""Generate a private SGLang collector copy that saves raw data for one matched TP0 P/D forward."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns


def profile_member(scheduler, trace, invoke, args, kwargs, fields=None):
    if fields is None:
        fields = trace.current
    mode = fields.get("mode")
    step = fields.get("step")
    rank = trace.ranks.get("rank")
    if getattr(scheduler, "_profile_member_attempted", False):
        return invoke(*args, **kwargs)
    if trace.role == "mixed":
        dp_rank = trace.ranks.get("dp_rank")
        if type(rank) is not int or type(dp_rank) is not int or rank != 4 * dp_rank or type(step) is not int:
            return invoke(*args, **kwargs)
        if os.environ.get("SGLANG_SHORT_DECODE_PROFILE") == "1":
            if (mode != "decode" or step < 8 or fields.get("batch_size") != 4
                    or fields.get("global_extend_for_profile") is not False):
                return invoke(*args, **kwargs)
        else:
            selected = os.environ.get("SGLANG_PREFILL_PROFILE_STEP")
            if (selected not in ("1", "32") or step != int(selected) or mode != "prefill"
                    or fields.get("scheduled_tokens") != 8192):
                return invoke(*args, **kwargs)
    elif rank != 0 or mode != trace.role or trace.role not in ("prefill", "decode"):
        return invoke(*args, **kwargs)
    scheduler._profile_member_attempted = True
    native = getattr(scheduler, "forward_ct", None)
    if type(native) is not int or native < 0 or type(step) is not int or step < 1:
        return invoke(*args, **kwargs)
    if trace.role == "mixed":
        name = f"Mixed_member/{mode}/{trace.rid}/TP{rank}/step{step}/iter{native}"
        directory = trace.path.parent / f"device-mixed-{mode}-TP{rank}-step{step}"
    else:
        name = f"PD_member/{trace.role}/{trace.bootstrap_room}/{trace.rid}/TP0/step{step}/iter{native}"
        directory = trace.path.parent / f"device-{trace.role}-TP0"
    marker_fields = {**fields, "scheduler_step": native}
    # The normal execution path must call the model exactly once, including on a recorder error.
    def note(phase, label, begin, end, source):
        try:
            trace.add(phase, label, begin, end, f"profile_member.py/{source}",
                      batch_scope=True, **marker_fields)
        except Exception:
            # A diagnostic failure must preserve the model result or exception.
            pass

    prof = None
    try:
        import torch
        import torch_npu
        npu_prof = torch_npu.profiler
        directory.mkdir(mode=0o700, exist_ok=False)
        prof = npu_prof.profile(
            activities=[npu_prof.ProfilerActivity.CPU, npu_prof.ProfilerActivity.NPU],
            record_shapes=False, profile_memory=False, with_stack=False,
            on_trace_ready=npu_prof.tensorboard_trace_handler(str(directory), analyse_flag=False),
            experimental_config=npu_prof._ExperimentalConfig(profiler_level=npu_prof.ProfilerLevel.Level1,
                                                             export_type=npu_prof.ExportType.Text),
        )
        prof.start()
    except Exception as exc:
        now = monotonic_ns()
        if prof is not None:
            try:
                prof.stop()
            except Exception:
                pass
        note("profiler.member", name, now, now, f"start-failed-{type(exc).__name__}")
        return invoke(*args, **kwargs)
    mark = None
    try:
        try:
            mark = torch.profiler.record_function(name)
            mark.__enter__()
        except Exception:
            mark = None
        begin = monotonic_ns()
        try:
            return invoke(*args, **kwargs)
        finally:
            end = monotonic_ns()
            status = "marker-missing"
            if mark is not None:
                try:
                    mark.__exit__(None, None, None)
                    status = "marker-recorded"
                except Exception as exc:
                    status = f"marker-failed-{type(exc).__name__}"
            note("profiler.member", name, begin, end, status)
    finally:
        stop_start = monotonic_ns()
        stop_status = "raw stop returned"
        try:
            prof.stop()
        except Exception as exc:
            stop_status = f"raw stop failed ({type(exc).__name__})"
        note("profiler.raw_stop", stop_status, stop_start, monotonic_ns(), "prof.stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collector", type=Path, help="Original sglang_scheduler_trace.py")
    parser.add_argument("output", type=Path, help="New private copy, loaded as sglang_scheduler_trace.py")
    args = parser.parse_args()
    original = args.collector.read_bytes()
    source = original.decode()
    old = "        result = invoke(*args, **kwargs)"
    if source.count(old) != 1 or "def worker(scheduler, source, invoke):" not in source:
        parser.error("unexpected collector version or worker layout")
    binding = ("        trace, profile_fields = current[0]\n" if "current = registry.current" in source
               else "        profile_fields = trace.current\n")
    new = ("        from profile_member import profile_member\n" + binding
           + "        result = profile_member(scheduler, trace, invoke, args, kwargs, profile_fields)")
    updated = source.replace(old, new).encode()
    compile(updated, str(args.output), "exec")
    with args.output.open("xb") as out:
        out.write(updated)
    print(json.dumps({"collector_sha256": hashlib.sha256(original).hexdigest(),
                      "profiled_collector_sha256": hashlib.sha256(updated).hexdigest()}))


if __name__ == "__main__":
    main()
