"""Collect one actual DeepInfer prefill and decode step from a single driver."""

import json
import os
from pathlib import Path


class PhaseWindow:
    def __init__(self, directory, rank):
        self.directory = directory
        self.rank = rank
        self.remaining_skips = {"prefill": 2, "decode": 12}
        self.completed = set()

    @classmethod
    def from_environment(cls, rank):
        path = os.environ.get("DEEPINFER_TASK18_PHASE_TRACE_DIR")
        wanted = int(os.environ.get("DEEPINFER_TASK18_PHASE_TRACE_RANK", "0"))
        return cls(Path(path), rank) if path and rank == wanted else None

    def run(self, execute, *, is_prompt, is_placeholder, sequences, query_rows):
        phase = "prefill" if is_prompt else "decode"
        if is_placeholder or sequences == 0 or phase in self.completed:
            return execute()
        if not (self.directory / "armed").is_file():
            return execute()
        if self.remaining_skips[phase]:
            self.remaining_skips[phase] -= 1
            return execute()

        import torch
        import torch_npu

        output = self.directory / f"rank{self.rank}-{phase}"
        output.mkdir(exist_ok=False)
        activity = torch_npu.profiler.ProfilerActivity
        writer = torch_npu.profiler.tensorboard_trace_handler(str(output))
        torch.npu.synchronize()
        with torch_npu.profiler.profile(activities=[activity.CPU, activity.NPU], on_trace_ready=writer):
            with torch.profiler.record_function(f"TASK18_DEEPINFER_{phase}_RANK{self.rank}"):
                result = execute()
            torch.npu.synchronize()
        self.completed.add(phase)
        receipt = {"rank": self.rank, "phase": phase, "sequences": sequences,
                   "query_rows": int(query_rows), "explicit_device_sync": True,
                   "trace_directory": output.name}
        tmp = output / "window.json.next"
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(output / "window.json")
        return result
