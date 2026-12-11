"""Observe when the preceding Decode result becomes readable within an Extend."""

from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import time


class CopyMilestones:
    layers_to_sample = (0, 1, 4, 9, 14, 19, 24, 29, 34, 39)
    step_limit = 96

    def __init__(self, root, dp, tp, layers):
        self.root = Path(root)
        self.dp = dp
        self.tp = tp
        self.layers = layers
        self.capture_count = 0
        self.armed = False
        self.event = None

    def checkpoint(self, name, *_):
        if self.event is None:
            return
        start = time.monotonic_ns()
        value = self.event.query()
        end = time.monotonic_ns()
        self.samples.append([name, start, end, value if type(value) is bool else None])

    def observe_layer(self, method, index, *args, **kwargs):
        self.checkpoint(f"target_layer_{index}_before")
        value = method(*args, **kwargs)
        self.checkpoint(f"target_layer_{index}_after")
        return value

    def invoke(self, scheduler, batch, prior, result):
        if self.capture_count >= self.step_limit or prior.forward_mode.name != "DECODE":
            return scheduler.run_batch(batch)
        if not self.armed:
            self.armed = (self.root / "arm.json").is_file()
            if not self.armed:
                return scheduler.run_batch(batch)
        event = getattr(result, "copy_done", None)
        if not callable(getattr(event, "query", None)):
            return scheduler.run_batch(batch)

        self.capture_count += 1
        self.event = event
        self.samples = []
        try:
            with ExitStack() as restore:
                for index in self.layers_to_sample:
                    if index >= len(self.layers):
                        continue
                    layer = self.layers[index]
                    name = "forward_hc_pre_from_prev"
                    original = getattr(layer, name)
                    if name in vars(layer):
                        restore.callback(setattr, layer, name, original)
                    else:
                        restore.callback(delattr, layer, name)
                    setattr(layer, name, partial(self.observe_layer, original, index))
                self.checkpoint("before_run_batch")
                current_result = scheduler.run_batch(batch)
                self.checkpoint("after_run_batch")
        finally:
            self.event = None

        row = {
            "dp": self.dp,
            "tp": self.tp,
            "step": batch.forward_iter,
            "previous_step": prior.forward_iter,
            "mode": batch.forward_mode.name,
            "extend_tokens": batch.extend_num_tokens or 0,
            "requests": batch.batch_size(),
            "disjoint": {req.rid for req in prior.reqs}.isdisjoint(req.rid for req in batch.reqs),
            "samples": self.samples,
        }
        with (self.root / f"rank-{self.tp}.jsonl").open("a") as stream:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        return current_result
