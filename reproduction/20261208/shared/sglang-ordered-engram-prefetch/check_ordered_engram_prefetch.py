"""Exercise the copied Prefill guard and event ordering with deterministic CPU fixtures."""

import argparse
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from prepare_ordered_engram_prefetch import MODEL, digest, edit_model


def check(source):
    assert digest(source) == MODEL
    compiled = ast.parse(edit_model(source.read_text()))
    method, = (node for node in ast.walk(compiled)
               if isinstance(node, ast.FunctionDef) and node.name == "_prefetch_engram_rows")
    events = []
    marks = []

    class FakeHashes:
        shape = (64, 2)
        empty = False

        def size(self, axis):
            assert axis == 0
            return 0 if self.empty else self.shape[0]

        def __getitem__(self, indexes):
            layer = indexes[1]
            return SimpleNamespace(layer=layer, record_stream=lambda stream: events.append(("record", layer)))

    stream = SimpleNamespace(
        wait_stream=lambda main: events.append(("wait", main)),
        record_event=lambda: events.append(("ready",)) or "event",
    )
    layers = [SimpleNamespace(engram=None) for _ in range(15)]
    for i in (1, 14):
        layers[i].engram = SimpleNamespace(
            embed=SimpleNamespace(_npu_ptrs=True), layer_hash_index=i,
            embed_rows=lambda hashes, batch, cp: events.append(("lookup", hashes.layer, cp)) or f"rows{hashes.layer}",
        )
    model = SimpleNamespace(
        engram_lookup_stream=stream, engram_layout=SimpleNamespace(layer_ids=(1, 14)),
        start_layer=0, end_layer=15, late_layer_start=None, layers=layers,
    )
    guards = {"capture": False, "breakable": False, "extend": True}
    scope = {
        "Optional": Optional, "ForwardBatch": object,
        "torch": SimpleNamespace(Tensor=FakeHashes,
                                  npu=SimpleNamespace(current_stream=lambda: "main", stream=lambda _: nullcontext()),
                                  distributed=SimpleNamespace(get_rank=lambda: 0)),
        "get_is_capture_mode": lambda: guards["capture"],
        "is_in_breakable_cuda_graph": lambda: guards["breakable"],
        "logger": SimpleNamespace(info=lambda message, *values: marks.append(values)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), source.name, "exec"), scope)
    prefetch = scope[method.name]
    args = FakeHashes(), SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: guards["extend"]),
        engram_staged_rows=None,
    )
    for layer, ids in [(14, None), (1, (1,)), (14, (14,)), (1, (1,))]:
        assert prefetch(model, *args, False, ids) == (layer, f"rows{layer}", "event")
        assert events[-4:] == [("wait", "main"), ("record", layer), ("lookup", layer, False), ("ready",)]
    assert marks == [(0, 1, 64), (0, 14, 64)]
    for guard in ("capture", "breakable", "extend"):
        guards[guard] = not guards[guard]
        assert prefetch(model, *args, False, (1,)) is None
        guards[guard] = not guards[guard]
    args[0].empty = True
    assert prefetch(model, *args, False, (1,)) is None
    args[0].empty = False
    args[1].engram_staged_rows = object()
    assert prefetch(model, *args, False, (14,)) is None
    args[1].engram_staged_rows = None
    model.late_layer_start = 14
    assert prefetch(model, *args, False, (14,)) is None
    assert len(events) == 16
    print("Ordered and legacy Engram Prefill guards, enqueue order and one-time witnesses passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    check(parser.parse_args().source)
