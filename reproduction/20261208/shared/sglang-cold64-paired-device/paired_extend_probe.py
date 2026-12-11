"""Capture one active and one Idle DP leader in the same global Extend."""

import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns


def choose_pair(counts):
    if len(counts) != 4 or not set(counts) <= {0, 8192}:
        return None
    if 0 not in counts or 8192 not in counts:
        return None
    return counts.index(8192), counts.index(0)


class PairProbe:
    def __init__(self, parallel, root):
        self.dp = parallel.dp_rank
        self.rank = parallel.tp_rank
        self.root = Path(root)
        self.done = False
        self.arm = None

    def invoke(self, native, batch, worker):
        if self.done:
            return worker(batch)
        counts = tuple(batch.global_num_tokens or ())
        pair = choose_pair(counts)
        if not pair:
            return worker(batch)
        if self.arm is None:
            file = self.root / "arm.json"
            if not file.is_file():
                return worker(batch)
            self.arm = json.loads(file.read_bytes())
        if native < self.arm["min_native_step"]:
            return worker(batch)
        self.done = True
        if self.dp not in pair:
            return worker(batch)
        role = "active" if self.dp == pair[0] else "idle"
        mode = "EXTEND" if role == "active" else "IDLE"
        if batch.forward_mode.name != mode or (batch.extend_num_tokens or 0) != counts[self.dp]:
            return worker(batch)

        return self.capture(native, batch, worker, role, counts, pair)

    def capture(self, step, batch, worker, role, counts, pair):
        directory = self.root / f"prof-{role}-tp{self.rank}"
        directory.mkdir(mode=0o700)
        marker = f"TASK18_PAIRED_EXTEND/{role}/tp{self.rank}/step{step}"
        status = {
            "marker": marker, "role": role, "dp": self.dp, "tp": self.rank, "pid": os.getpid(),
            "step": step, "global_tokens": counts, "role_dps": pair, "local_mode": batch.forward_mode.name,
            "arm_min_step": self.arm["min_native_step"], "wall_before_start_ns": time_ns(),
        }
        profile_started = False
        try:
            import torch
            from torch_npu import profiler as config

            profile = config.profile(
                activities=[config.ProfilerActivity.CPU, config.ProfilerActivity.NPU],
                record_shapes=False, profile_memory=False, with_stack=False,
                on_trace_ready=config.tensorboard_trace_handler(str(directory), analyse_flag=False),
                experimental_config=config._ExperimentalConfig(
                    profiler_level=config.ProfilerLevel.Level1, export_type=config.ExportType.Text,
                ),
            )
            profile.start()
            profile_started = True
            with torch.profiler.record_function(marker):
                status["host_start_ns"] = monotonic_ns()
                status["wall_host_start_ns"] = time_ns()
                try:
                    return worker(batch)
                finally:
                    status["host_end_ns"] = monotonic_ns()
                    status["matched_forward_iter"] = batch.forward_iter == step
        finally:
            try:
                if profile_started:
                    profile.stop()
                    status["profile_stopped"] = True
            finally:
                status["wall_after_stop_ns"] = time_ns()
                (directory / "capture.json").write_text(json.dumps(status, indent=2) + "\n")
