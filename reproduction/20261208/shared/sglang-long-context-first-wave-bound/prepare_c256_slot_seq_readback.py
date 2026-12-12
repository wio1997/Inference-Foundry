"""Bind request-slot length fences to the pinned NPU scheduler call sites."""

from hashlib import sha256
from types import SimpleNamespace

from c256_slot_length_readback import SlotPublications, slot_keys
from prepare_c256_npu_seq_readback import CPU_PULL, MOUNT, SOURCE_SHA
from stage_c256_scheduler_interval_trial import SCHEDULER, SCHEDULER_SHA


OPTION = "SGLANG_TASK18_NPU_SLOT_SEQ_LEN_COPY"
SUPPORT = "c256_slot_length_readback.py"


def replace(source, anchor, replacement):
    assert source.count(anchor) == 1, anchor
    return source.replace(anchor, replacement, 1)


def render_future_map(raw):
    assert sha256(raw).hexdigest() == SOURCE_SHA
    source = raw.decode()
    source = replace(source, "from dataclasses import dataclass\n",
                     "from dataclasses import dataclass\nimport os\n")
    source = replace(source, "import msgspec\nimport torch\n",
                     "import msgspec\nimport torch\n\nfrom c256_slot_length_readback import SlotLengthReadback\n")
    init = "        self.publish_ready = None  # lazy device.Event(); only spec_v2 needs it\n"
    source = replace(source, init, init + f'''        self.task18_slot_readback = None
        if (
            torch.device(self.device).type == "npu" and self.spec_algo.is_dspark()
            and not _DEBUG_ASSERT and os.getenv("{OPTION}") == "1"
        ):
            self.task18_slot_readback = SlotLengthReadback(self.device, self.req_pool_size)
''')
    native_publish = """        confidence: Optional[torch.Tensor] = None,
    ) -> None:
        indices = future_indices
        if indices.shape[0] == 0:
            return  # DP idle
"""
    tracked_publish = """        confidence: Optional[torch.Tensor] = None,
        *,
        task18_slot_keys=None,
    ) -> None:
        indices = future_indices
        if indices.shape[0] == 0:
            return  # DP idle
"""
    source = replace(source, native_publish, tracked_publish)
    recorded = """            self._publish_fresh = True
        if publish_confidence:
"""
    source = replace(source, recorded, """            self._publish_fresh = True
            if self.task18_slot_readback is not None:
                self.task18_slot_readback.publish(task18_slot_keys)
        if publish_confidence:
""")
    source = replace(source, CPU_PULL, """        tracked = self.task18_slot_readback
        if tracked is not None and self.publish_ready is not None and not stream_ordered:
            if tracked.read(batch, fi, self.new_seq_lens_buf, self.publish_ready):
                return

""" + CPU_PULL)
    compile(source, MOUNT, "exec")
    return source


def render_scheduler(raw):
    assert sha256(raw).hexdigest() == SCHEDULER_SHA
    source = raw.decode()
    old = '''                            fwd_kwargs["on_publish"] = partial(
                                self.future_map.publish, future_indices
                            )
'''
    new = '''                            tracked_lengths = getattr(self.future_map, "task18_slot_readback", None)
                            if tracked_lengths is None:
                                fwd_kwargs["on_publish"] = partial(
                                    self.future_map.publish, future_indices
                                )
                            else:
                                keys = tracked_lengths.begin_forward(batch, future_indices)
                                fwd_kwargs["on_publish"] = partial(
                                    self.future_map.publish, future_indices, task18_slot_keys=keys
                                )
'''
    source = replace(source, old, new)
    compile(source, SCHEDULER, "exec")
    return source


def check():
    first, latest = object(), object()
    old = ((1, "first"), (2, "second"))
    tab = SlotPublications()
    tab.publish(old, first)
    assert tab.fences(old) == [first]
    tab.invalidate(((2, "second"),))
    assert tab.fences(((1, "first"),)) == [first]
    assert tab.fences(old) is None
    tab.publish(((2, "second"),), latest)
    assert tab.fences(old) == [first, latest]
    assert tab.fences(((1, "reused"),)) is None
    tab.publish(None, latest)
    assert tab.fences(old) is None
    indices = SimpleNamespace(shape=(2,))
    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"), ndim=1, tolist=lambda: [1, 2])
    reqs = [SimpleNamespace(rid=rid, kv=SimpleNamespace(req_pool_idx=idx)) for idx, rid in old]
    batch = SimpleNamespace(req_pool_indices=indices, req_pool_indices_cpu=cpu, reqs=reqs)
    assert slot_keys(batch, indices, 17) == old
    batch.reqs.reverse()
    assert slot_keys(batch, indices, 17) is None
    return {"tracked_last_writer": True, "retains_unrelated_rows": True, "rejects_reused_slot_identity": True,
            "unknown_publication_clears_tracking": True, "checks_cpu_slot_order_against_requests": True}
