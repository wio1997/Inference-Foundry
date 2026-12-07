"""Compare the actual Engram methods with bounded eager gate rows."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def extract(path, graph):
    tree = ast.parse(path.read_bytes())
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engram")
    functions = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("forward", "_apply_gate")]
    scope = {"torch": torch, "in_acl_graph": lambda: graph, "_ENGRAM_GATE_CLAMP": 1e-6}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope


def check(original, candidate, count, *, dim, rotate, mask_kind, graph):
    before, after = extract(original, graph), extract(candidate, graph)
    hc = 4
    hidden = torch.randn((count, hc, dim), dtype=torch.bfloat16).mul_(0.15)
    rows = torch.randn((count, 2, 4), dtype=hidden.dtype).mul_(0.15)
    # Projection results are identical and supplied to both real gate methods.
    kv = torch.randn((count, (hc + 1) * dim), dtype=hidden.dtype).mul_(0.15)
    block = torch.linalg.qr(torch.randn((32, 32))).Q.contiguous() if rotate else None
    class Projection:
        weight = rows

        def __call__(self, _):
            return kv

    model = SimpleNamespace(wkv=Projection(), embed=lambda _: rows, eps=1e-6,
                            gate_unrotate=block, eager_gate_rows=512,
                            q_weight=torch.randn((hc, dim), dtype=hidden.dtype),
                            k_weight=torch.randn((hc, dim), dtype=hidden.dtype))
    masks = {"none": None, "broadcast_false": torch.zeros(1, dtype=torch.bool),
             "alternating": torch.arange(count) % 3 != 0}
    seen = []

    def apply(local, local_kv, mask):
        seen.append(len(local))
        return after["_apply_gate"](model, local, local_kv, mask)

    model._apply_gate = apply
    mask = masks[mask_kind]
    expected = before["forward"](model, hidden, rows, mask, prefetched=rows)
    actual = after["forward"](model, hidden, rows, mask, prefetched=rows)
    assert torch.equal(expected, actual), (count, dim, rotate, mask_kind)
    assert seen == ([count] if graph or count <= 512 else
                    [min(512, count - offset) for offset in range(0, count, 512)])
    return {"rows": count, "hidden": dim, "rotate": rotate, "mask": mask_kind,
            "force_graph_context": graph, "gate_calls": seen, "exact": True}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7711)
    original, candidate = map(Path, sys.argv[1:3])
    cases = [(0, 64, False, "none", False), (512, 64, False, "alternating", False),
             (513, 5120, True, "alternating", False), (1027, 5120, False, "none", False),
             (517, 64, True, "broadcast_false", False), (513, 64, True, "alternating", True)]
    with torch.inference_mode():
        for count, dim, rotate, mask_kind, graph in cases:
            print(json.dumps(check(original, candidate, count, dim=dim, rotate=rotate,
                                   mask_kind=mask_kind, graph=graph)))
