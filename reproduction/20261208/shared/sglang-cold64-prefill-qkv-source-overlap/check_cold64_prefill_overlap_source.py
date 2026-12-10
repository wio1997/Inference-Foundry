"""Verify the rendered prefill operations and stream ordering on the pinned source."""

import argparse
import ast
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


def methods(path):
    tree = ast.parse(path.read_text())
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef)
            and any(isinstance(f, ast.FunctionDef) and f.name == "_forward_prepare" for f in node.body))
    return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}


def npu_branch(method):
    branch, = (node for node in ast.walk(method) if isinstance(node, ast.If)
               and ast.unparse(node.test) == "_is_npu")
    return branch.body


def normalized_ops(before, after):
    old = npu_branch(before["_forward_prepare"])[1:]
    new = after["_prepare_npu_q_and_swa"].body[:-1]
    old = [node for node in old if ast.unparse(node) != "kv = None"]
    def assigns_rope(node):
        return (isinstance(node, ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0], ast.Tuple)
                and [item.id for item in node.targets[0].elts if isinstance(item, ast.Name)]==["cos4","sin4"])
    rope_before, = (node for node in old if assigns_rope(node))
    rope_after = next(n for n in new if isinstance(n, ast.If) and ast.unparse(n.test) == "rope is None")
    unpack, = (node for node in new if assigns_rope(node))
    assert ast.dump(rope_before.value) == ast.dump(rope_after.body[0].value)
    assert [ast.dump(n) for n in old if n is not rope_before] == [
        ast.dump(n) for n in new if n not in (rope_after, unpack)
    ]
    return len(old)


def exercise(after, enabled, rows, fail_sources=False, actual_a3=True):
    ledger = []
    active = "current"
    bf16 = object()

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, prior):
            ledger.append(("wait", self.name, prior.name))

    current, side = Stream("current"), Stream("side")

    @contextmanager
    def switch(stream):
        nonlocal active
        assert stream is side and active == "current"
        active = stream.name
        try:
            yield
        finally:
            active = "current"

    class Tensor:
        dtype = bf16
        device = "fixture"
        shape = (rows, 17)

        def record_stream(self, stream):
            ledger.append(("record", stream.name))

    def trace(name, result=None):
        def visit(*_args, **_kwargs):
            ledger.append((name, active))
            return result
        return visit

    def sources(**_kwargs):
        ledger.append(("sources", active))
        if fail_sources:
            raise RuntimeError("sources failed")

    gate = after["_eager_a3_prefill_qkv_stream"]
    fixture_branch = ast.parse(
        "def prepare(self, x, positions, forward_batch, attn_backend, q_lora, qkv_a, q_out):\n"
        "    use_cp = unified = npu_prefill_sources_done = False\n"
        "    return None\n"
    )
    fixture_branch.body[0].body[1:1] = npu_branch(after["_forward_prepare"])
    fixture_branch.body[0].body[-1] = ast.parse("return q, kv, npu_prefill_sources_done").body[0]
    fixture_branch.body.insert(0, gate)
    environment = {
        "_TASK18_C64_PREFILL_QKV_OVERLAP": enabled,
        "_low_ratio_sources_break": lambda *_args: False,
        "get_is_capture_mode": lambda: False,
        "is_in_breakable_cuda_graph": lambda: False,
        "torch": SimpleNamespace(bfloat16=bf16, npu=SimpleNamespace(
            current_stream=lambda _device:current, stream=switch)),
    }
    exec(compile(ast.fix_missing_locations(fixture_branch), "<stream-order-fixture>", "exec"), environment)
    values = Tensor()
    self = SimpleNamespace(
        _eager_a3_prefill_qkv_stream=lambda *args:environment[gate.name](self,*args),
        _prepare_npu_q_and_swa=trace("qkv", values),
        q_norm=trace("norm", values),
        _get_npu_rope_position_cache=trace("rope",(values,values)),
        _note_eager_a3_prefill_qkv_overlap=trace("enabled"),
        is_dsv41=True, alt_streams=(None,None,side), compress_ratio=2, compressor=object(), indexer=None,
    )
    kind = "A3V41AttentionBackend" if actual_a3 else "DifferentAttentionBackend"
    backend = type(kind, (), {})()
    backend.forward_low_ratio_sources = sources
    batch = SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"))
    args = (self, values, values, batch, backend, values, None, None)
    if fail_sources:
        try:
            environment["prepare"](*args)
        except RuntimeError as exc:
            assert str(exc) == "sources failed" and ledger[-1] == ("wait", "current", "side")
        else:
            raise AssertionError("The exception was swallowed")
    else:
        answer = environment["prepare"](*args)
        active_path = enabled and rows == 8192 and actual_a3
        assert answer == (values, None, active_path)
        ledger = [item for item in ledger if item[0] != "record"]
        expected = [("norm","current"),("qkv","current")]
        if active_path:
            expected = [("norm","current"),("rope","current"),("wait","side","current"),
                        ("qkv","side"),("sources","current"),("wait","current","side"),("enabled","current")]
        assert ledger == expected


def verify(source, candidate):
    before, after = methods(source), methods(candidate)
    count = normalized_ops(before, after)
    for args in ((False,8192), (True,4096), (True,8192), (True,8192,True), (True,8192,False,False)):
        exercise(after, *args)
    return {"reference_sha256":sha256(source.read_bytes()).hexdigest(),
            "candidate_sha256":sha256(candidate.read_bytes()).hexdigest(),
            "same_qkv_statement_count":count,
            "python_order_fixtures":["disabled","unsupported_rows","side_stream_before_attention","failure_join","unexpected_backend_fallback"],
            "scope":"Python source and call ordering. No NPU numerical or latency claims."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("candidate",type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2))
