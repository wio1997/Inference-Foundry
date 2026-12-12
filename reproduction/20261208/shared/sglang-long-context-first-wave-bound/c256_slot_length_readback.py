"""Track the last known sequence-length publisher for each request slot."""

import logging
from time import time_ns


class SlotPublications:
    def __init__(self):
        self.entries = {}

    def invalidate(self, keys):
        if keys is None:
            self.entries.clear()
        else:
            for slot, _ in keys:
                self.entries.pop(slot, None)

    def publish(self, keys, event):
        if keys is None:
            self.entries.clear()
        else:
            for slot, request in keys:
                self.entries[slot] = (request, event)

    def fences(self, keys):
        events = []
        for slot, request in keys:
            existing = self.entries.get(slot)
            if existing is None or existing[0] != request:
                return None
            if not any(existing[1] is known for known in events):
                events.append(existing[1])
        return events


def slot_keys(batch, indices, rows):
    device_indices = getattr(batch, "req_pool_indices", None)
    cpu = getattr(batch, "req_pool_indices_cpu", None)
    if device_indices is None or cpu is None or cpu.device.type != "cpu" or cpu.ndim != 1:
        return None
    if indices is not device_indices and (
        indices.shape != device_indices.shape or indices.dtype != device_indices.dtype
        or indices.device != device_indices.device or indices.stride() != device_indices.stride()
        or indices.data_ptr() != device_indices.data_ptr()
    ):
        return None
    ids = cpu.tolist()
    if tuple(indices.shape) != (len(ids),) or len(ids) != len(batch.reqs) or len(set(ids)) != len(ids):
        return None
    keys = []
    for idx, req in zip(ids, batch.reqs):
        rid = getattr(req, "rid", None)
        if type(idx) is not int or not 0 < idx < rows or not isinstance(rid, str) or not rid:
            return None
        if getattr(getattr(req, "kv", None), "req_pool_idx", None) != idx:
            return None
        keys.append((idx, rid))
    return tuple(keys)


class SlotLengthReadback:
    def __init__(self, device, rows):
        self.device, self.rows = device, rows
        self.publications = SlotPublications()
        self.stream = None
        self.pinned = None
        self.counts = {}
        self.calls = 0

    def begin_forward(self, batch, indices):
        keys = slot_keys(batch, indices, self.rows)
        self.publications.invalidate(keys)
        return keys

    def publish(self, keys):
        if not keys:
            self.publications.publish(keys, None)
            return
        import torch

        fence = torch.get_device_module(self.device).Event()
        fence.record()
        self.publications.publish(keys, fence)

    def record(self, outcome):
        self.calls += 1
        self.counts[outcome] = self.counts.get(outcome, 0) + 1
        if self.counts[outcome] == 1 or self.calls % 128 == 0:
            fields = " ".join(f"{name}={value}" for name, value in sorted(self.counts.items()))
            logging.getLogger(__name__).info(
                "TASK18_NPU_SLOT_SEQ_LEN calls=%d epoch_ns=%d %s", self.calls, time_ns(), fields
            )

    def read(self, batch, indices, source, global_event):
        keys = slot_keys(batch, indices, self.rows)
        if not keys:
            self.record("unknown_slot_identity")
            return False
        fences = self.publications.fences(keys)
        if not fences:
            self.record("untracked_writer")
            return False
        import torch

        device_module = torch.get_device_module(self.device)
        if self.stream is None:
            self.stream = device_module.Stream()
            self.pinned = torch.empty((self.rows,), dtype=torch.int64, pin_memory=True)
        for fence in fences:
            self.stream.wait_event(fence)
        with device_module.stream(self.stream):
            for i, (slot, _) in enumerate(keys):
                self.pinned[i:i + 1].copy_(source[slot:slot + 1], non_blocking=True)
        self.stream.synchronize()
        batch.seq_lens_cpu = self.pinned[:len(keys)].clone()
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        self.record("slot_copy_global_pending" if not global_event.query() else "slot_copy_global_ready")
        return True
