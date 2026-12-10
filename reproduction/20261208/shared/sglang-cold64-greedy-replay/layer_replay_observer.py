"""Record small per-layer tensor samples during an explicitly armed cold request."""

import base64
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

import torch
import torch.distributed as dist


TRACE_DIR = Path("/task/greedy-replay")
ARM = TRACE_DIR / "layer-probe-arm.json"
PROFILE = 65536
FIELDS = ("streams", "pre", "input", "stats")
SUBLAYERS = range(20, 25)
_active = ContextVar("active_sublayer_replay", default=None)


def sublayer_tensor(tag, value):
    active = _active.get()
    if active is not None:
        observer, layer = active
        observer.tensor(tag, layer, "output", value)


def sublayer_state(tag, state):
    active = _active.get()
    if active is not None:
        observer, layer = active
        observer.state(tag, layer, state)


class Observer:
    def __init__(self, arm, rank, prefix, rows):
        self.arm = arm
        self.rank = rank
        self.prefix = prefix
        self.rows = rows
        self.items = []
        self.native_moe_layers = []

    @classmethod
    def begin(cls, batch):
        if not ARM.exists() or not batch.forward_mode.is_extend_without_speculative():
            return None
        prefixes, lengths = batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
        if prefixes is None or lengths is None or len(prefixes) != 1 or len(lengths) != 1:
            return None
        prefix, rows = int(prefixes[0]), int(lengths[0])
        if rows <= 0 or not 0 <= prefix <= PROFILE - rows:
            return None
        return cls(json.loads(ARM.read_bytes()), dist.get_rank(), prefix, rows)

    def tensor(self, label, layer, field, value):
        if not isinstance(value, torch.Tensor) or not value.ndim or value.shape[0] == 0:
            return
        row = value[-1].reshape(-1)[:256].detach().clone()
        self.items.append((label, layer, field, list(value.shape), row))

    def state(self, label, layer, state):
        for name in FIELDS:
            value = getattr(state, name, None)
            if hasattr(value, "_fields"):
                for field in value._fields:
                    self.tensor(label, layer, f"{name}.{field}", getattr(value, field))
            else:
                self.tensor(label, layer, name, value)

    @contextmanager
    def sublayer(self, layer):
        if layer not in SUBLAYERS:
            yield
            return
        token = _active.set((self, layer))
        try:
            yield
        finally:
            _active.reset(token)

    def finish(self):
        items = []
        for label, layer, field, shape, sample in self.items:
            value = sample.cpu().contiguous()
            raw = bytes(value.view(torch.uint8).tolist())
            items.append({"event": label, "layer": layer, "field": field, "shape": shape,
                          "dtype": str(value.dtype), "bits": base64.b64encode(raw).decode()})
        name = f"layer-probe-rank-{self.rank:02}.jsonl"
        with (TRACE_DIR / name).open("a", encoding="utf-8") as out:
            out.write(json.dumps({"arm": self.arm, "rank": self.rank, "prefix": self.prefix,
                                  "rows": self.rows, "samples": items, "native_moe_layers": self.native_moe_layers},
                                 separators=(",", ":")) + "\n")
