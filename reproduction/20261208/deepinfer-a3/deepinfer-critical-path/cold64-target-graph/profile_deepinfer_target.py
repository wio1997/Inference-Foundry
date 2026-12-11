"""Capture one real target graph outside the normal device-timing scope."""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns


ROOT = os.environ.get("DEEPINFER_TASK18_TARGET_PROFILE_DIR")
DONE = False


def profile_context(eligible, graph_rows, requests):
    if not ROOT or DONE or not eligible or graph_rows != 10 or requests != 2:
        return nullcontext(None)
    import torch.distributed as dist

    if dist.get_rank() != 0:
        return nullcontext(None)
    root = Path(ROOT)
    arm = root / "arm.json"
    if not arm.is_file() or time_ns() < json.loads(arm.read_bytes())["after_epoch_ns"]:
        return nullcontext(None)
    return _profile(root, graph_rows, requests)


@contextmanager
def _profile(root, graph_rows, requests):
    global DONE
    import torch
    from torch_npu import profiler as config

    DONE = True
    raw = root / "raw"
    raw.mkdir(mode=0o700)
    marker = f"TASK18_DEEPINFER_TARGET/rank0/rows{graph_rows}"
    profiler = config.profile(
        activities=[config.ProfilerActivity.CPU, config.ProfilerActivity.NPU],
        record_shapes=False, profile_memory=False, with_stack=False,
        on_trace_ready=config.tensorboard_trace_handler(str(raw), analyse_flag=False),
        experimental_config=config._ExperimentalConfig(
            profiler_level=config.ProfilerLevel.Level1, export_type=config.ExportType.Text),
    )
    profiler.start()
    data = {"marker": marker, "pid": os.getpid(), "rank": 0, "graph_rows": graph_rows, "requests": requests,
            "wall_start_ns": time_ns(), "host_start_ns": monotonic_ns()}
    try:
        yield torch.profiler.record_function(marker)
    finally:
        data["host_end_ns"] = monotonic_ns()
        data["wall_end_ns"] = time_ns()
        profiler.stop()
        data["stopped"] = True
        (root / "capture.json").write_text(json.dumps(data, indent=2) + "\n")
