"""Render an opt-in NPU sequence-length copy path from the pinned FutureMap."""

import ast
from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace


SOURCE_SHA = "e0e7ebf3bf688b456d824678156379cc874505ce89dd6dfdf8bd0916948d45c0"
OPTION = "SGLANG_TASK18_NPU_READY_SEQ_LEN_COPY"
MOUNT = "/sgl-workspace/sglang/python/sglang/srt/managers/overlap_utils.py"
ENTRY = "    def resolve_seq_lens_cpu(\n"
CPU_PULL = '''        if self.fwd_prepare_d2h_stream is None or self.publish_ready is None:
            batch.seq_lens_cpu = batch.seq_lens.cpu()  # bootstrap / non-CUDA
'''

HELPER = '''
    def _record_task18_npu_length_copy(self, outcome):
        stats = self._task18_npu_length_stats
        stats[outcome] = stats.get(outcome, 0) + 1
        self._task18_npu_length_calls += 1
        if stats[outcome] == 1 or self._task18_npu_length_calls % 128 == 0:
            fields = " ".join(f"{name}={count}" for name, count in sorted(stats.items()))
            logging.getLogger(__name__).info(
                "TASK18_NPU_READY_SEQ_LEN calls=%d epoch_ns=%d %s", self._task18_npu_length_calls, time_ns(), fields
            )

    def _read_task18_npu_lengths(self, batch, indices):
        published = self.publish_ready
        fresh = self._publish_fresh
        self._publish_fresh = False
        if published is None or not fresh:
            self._record_task18_npu_length_copy("no_fresh_publication")
            return False
        if indices is not batch.req_pool_indices or batch.req_pool_indices_cpu is None:
            self._record_task18_npu_length_copy("unknown_slot_identity")
            return False
        if not published.query():
            self._record_task18_npu_length_copy("producer_pending")
            return False
        if self._task18_npu_length_stream is None:
            self._task18_npu_length_stream = torch.get_device_module(self.device).Stream()
            self._task18_npu_length_buffer = torch.empty(
                (self.req_pool_size,), dtype=torch.int64, pin_memory=True
            )
        stream = self._task18_npu_length_stream
        pinned = self._task18_npu_length_buffer
        stream.wait_event(published)
        with torch.get_device_module(self.device).stream(stream):
            pinned.copy_(self.new_seq_lens_buf, non_blocking=True)
        stream.synchronize()
        batch.seq_lens_cpu = pinned[batch.req_pool_indices_cpu]
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        self._record_task18_npu_length_copy("private_copy")
        return True

'''


def render(raw):
    assert sha256(raw).hexdigest() == SOURCE_SHA
    source = raw.decode()
    setup = '        self.publish_ready = None  # lazy device.Event(); only spec_v2 needs it\n'
    enabled = f'''        self._task18_npu_length_copy = (
            torch.device(self.device).type == "npu" and self.spec_algo.is_dspark()
            and not _DEBUG_ASSERT and os.getenv("{OPTION}") == "1"
        )
        if self._task18_npu_length_copy:
            self._task18_npu_length_calls = 0
            self._task18_npu_length_stats = {{}}
            self._task18_npu_length_stream = None
            self._task18_npu_length_buffer = None
'''
    use = '''
        if self._task18_npu_length_copy and not stream_ordered:
            if self._read_task18_npu_lengths(batch, fi):
                return

'''
    for old, new in (
        ("from dataclasses import dataclass\n", "from dataclasses import dataclass\nimport logging\nimport os\nfrom time import time_ns\n"),
        (setup, setup + enabled),
        (ENTRY, HELPER + ENTRY),
        (CPU_PULL, use + CPU_PULL),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new, 1)
    compile(source, MOUNT, "exec")
    return source


def check(rendered):
    owner, = (node for node in ast.parse(rendered).body if isinstance(node, ast.ClassDef) and node.name == "FutureMap")
    node, = (member for member in owner.body if isinstance(member, ast.FunctionDef) and member.name == "_read_task18_npu_lengths")
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), MOUNT, "exec"), scope)
    resolve = scope[node.name]
    outcomes = []
    slots = object()
    batch = SimpleNamespace(req_pool_indices=slots, req_pool_indices_cpu=[1])
    future = SimpleNamespace(publish_ready=None, _publish_fresh=False, _record_task18_npu_length_copy=outcomes.append)
    assert not resolve(future, batch, slots)
    future.publish_ready = SimpleNamespace(query=lambda: True)
    future._publish_fresh = True
    assert not resolve(future, batch, object())
    assert not future._publish_fresh
    future._publish_fresh = True
    future.publish_ready.query = lambda: False
    assert not resolve(future, batch, slots)
    assert outcomes == ["no_fresh_publication", "unknown_slot_identity", "producer_pending"]
    events = []

    class Pinned:
        def copy_(self, src, *, non_blocking):
            assert non_blocking and src == [10, 20]
            events.append("copy")

        def __getitem__(self, indices):
            assert indices == [1] and events[-1] == "complete"
            return SimpleNamespace(sum=lambda: 20)

    ready = SimpleNamespace(query=lambda: True)

    def wait(event):
        assert event is ready
        events.append("wait_latest")

    stream = SimpleNamespace(wait_event=wait, synchronize=lambda: events.append("complete"))
    scope["torch"] = SimpleNamespace(get_device_module=lambda device: SimpleNamespace(stream=lambda value: nullcontext()))
    future.publish_ready = ready
    future._publish_fresh = True
    future.device = "npu:0"
    future.new_seq_lens_buf = [10, 20]
    future._task18_npu_length_stream = stream
    future._task18_npu_length_buffer = Pinned()
    assert resolve(future, batch, slots)
    assert events == ["wait_latest", "copy", "complete"] and batch.seq_lens_sum == 20
    assert outcomes[-1] == "private_copy" and not future._publish_fresh
    return {"fallback_reasons_verified": outcomes[:-1], "freshness_consumed_on_any_eligible_npu_call": True,
            "published_event_precedes_copy_and_host_indexing": True, **check_device_guard(rendered)}


def check_device_guard(rendered):
    candidate, = (node for node in ast.walk(ast.parse(rendered)) if isinstance(node, ast.BoolOp)
                  and "torch.device(self.device).type" in ast.unparse(node)
                  and "os.getenv" in ast.unparse(node))
    decision = compile(ast.Expression(candidate), MOUNT, "eval")

    def device(value):
        return SimpleNamespace(type=value.split(":", 1)[0]) if isinstance(value, str) else value

    env = {"torch": SimpleNamespace(device=device), "os": SimpleNamespace(getenv=lambda _: "1"),
           "_DEBUG_ASSERT": False}
    spec = SimpleNamespace(is_dspark=lambda: True)
    for value, expected in (("npu", True), ("npu:0", True), (SimpleNamespace(type="npu"), True), ("cpu", False)):
        env["self"] = SimpleNamespace(device=value, spec_algo=spec)
        assert eval(decision, env) == expected
    return {"accepts_npu_device_strings_and_objects": True}
