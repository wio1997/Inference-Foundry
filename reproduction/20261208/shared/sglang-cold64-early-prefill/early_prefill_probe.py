"""Capture one early 8192-token active Prefill and retain the four host timelines."""

import json
from pathlib import Path
from time import monotonic_ns, time_ns


class EarlyPrefillProbe:
    def __init__(self, dp, rank, directory):
        self.dp = dp
        self.rank = rank
        self.root = Path(directory)
        self.armed = None
        self.sampled = 0
        self.profiled = False

    def invoke(self, step, batch, running, worker):
        local_tokens = int(batch.extend_num_tokens or 0)
        if local_tokens != 8192 or self.sampled >= 96:
            return worker(batch)
        if self.armed is None:
            control = self.root / "arm.json"
            if not control.is_file():
                return worker(batch)
            self.armed = json.loads(control.read_bytes())
        # Use a bounded formal diagnostic window. The client SQLite audit later
        # determines whether the profiled round preceded the first refill.
        if time_ns() - self.armed["cli_start_ns"] > 70_000_000_000:
            return worker(batch)

        self.sampled += 1
        profile = self.rank == 0 and running > 0 and not self.profiled
        data = {"step": step, "dp": self.dp, "tp": self.rank, "local_prefill_tokens": local_tokens,
                "global_tokens": list(batch.global_num_tokens or ()), "running_at_dispatch": running,
                "device_profile_requested": profile, "requested_wall_ns": time_ns()}
        try:
            if not profile:
                return self._run(worker, batch, data)
            self.profiled = True
            return self._profile(worker, batch, data)
        finally:
            data["forward_iter_matched"] = batch.forward_iter == step
            with (self.root / f"extend-dp{self.dp}.jsonl").open("a") as writer:
                writer.write(json.dumps(data) + "\n")

    def _run(self, worker, batch, data):
        data["host_start_ns"] = monotonic_ns()
        data["wall_start_ns"] = time_ns()
        try:
            return worker(batch)
        finally:
            data["host_end_ns"] = monotonic_ns()
            data["wall_end_ns"] = time_ns()

    def _profile(self, worker, batch, data):
        import torch
        from torch_npu import profiler as config

        path = self.root / "prof-active-tp0"
        path.mkdir(mode=0o700)
        marker = f"TASK18_EARLY_ACTIVE_PREFILL/tp0/step{data['step']}"
        data["marker"] = marker
        profile = config.profile(
            activities=[config.ProfilerActivity.CPU, config.ProfilerActivity.NPU],
            record_shapes=False, profile_memory=False, with_stack=False,
            on_trace_ready=config.tensorboard_trace_handler(str(path), analyse_flag=False),
            experimental_config=config._ExperimentalConfig(
                profiler_level=config.ProfilerLevel.Level1, export_type=config.ExportType.Text),
        )
        profile.start()
        try:
            with torch.profiler.record_function(marker):
                return self._run(worker, batch, data)
        finally:
            profile.stop()
            data["profile_stopped"] = True
            data["profile_stop_wall_ns"] = time_ns()
            (path / "capture.json").write_text(json.dumps(data, indent=2) + "\n")
