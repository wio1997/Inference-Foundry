"""Check actual gate numerics and storage ownership using frozen model methods."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from check_pr3011_engram_gate import extract


def check(original, candidate, *, rows, dim, graph, own, noncontiguous, autograd, rotate, mask_kind):
    before, after = extract(original, graph), extract(candidate, graph)
    hidden = torch.randn((rows, 4, dim), dtype=torch.bfloat16)
    if noncontiguous:
        hidden = hidden.transpose(0, 1).contiguous().transpose(0, 1)
    baseline = hidden.clone()
    embed = torch.randn((rows, 2, 4), dtype=torch.bfloat16)
    kv = torch.randn((rows, 5 * dim), dtype=torch.bfloat16)
    block = torch.linalg.qr(torch.randn((32, 32))).Q.contiguous() if rotate else None
    masks = {"none": None, "broadcast": torch.zeros(1, dtype=torch.bool), "pattern": torch.arange(rows) % 3 != 0}
    mask = masks[mask_kind]

    class Projection:
        weight = embed

        def __call__(self, _):
            return kv

    model = SimpleNamespace(wkv=Projection(), embed=lambda _: embed, eps=1e-6, eager_gate_rows=512,
                            gate_unrotate=block, q_weight=torch.randn((4, dim), dtype=torch.bfloat16),
                            k_weight=torch.randn((4, dim), dtype=torch.bfloat16))
    with (nullcontext() if autograd else torch.inference_mode()):
        model._apply_gate = lambda h, v, m: before["_apply_gate"](model, h, v, m)
        expected = before["forward"](model, baseline, embed, mask, prefetched=embed)
        model._apply_gate = lambda h, v, m: after["_apply_gate"](model, h, v, m)
        actual = after["forward"](model, hidden, embed, mask, prefetched=embed, reuse_hidden=own)
    should_reuse = rows > 512 and own and not graph and not noncontiguous and not autograd
    assert torch.equal(expected, actual)
    assert (actual.data_ptr() == hidden.data_ptr()) is should_reuse
    assert torch.equal(hidden, actual if should_reuse else baseline)
    return {"rows": rows, "dimension": dim, "graph": graph, "owned": own, "noncontiguous": noncontiguous,
            "autograd": autograd, "mask": mask_kind, "rotate": rotate, "reused": should_reuse, "exact": True}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(8711)
    source, generated = map(Path, sys.argv[1:3])
    cases = (
        (513, 5120, False, True, False, False, True, "pattern"),
        (1027, 5120, False, True, False, False, False, "none"),
        (517, 64, False, True, False, False, True, "broadcast"),
        (513, 64, False, False, False, False, True, "pattern"),
        (513, 64, True, True, False, False, True, "pattern"),
        (513, 64, False, True, True, False, False, "none"),
        (513, 64, False, True, False, True, False, "none"),
        (512, 64, False, True, False, False, False, "none"),
    )
    for rows, dim, graph, own, noncontiguous, autograd, rotate, mask in cases:
        result = check(source, generated, rows=rows, dim=dim, graph=graph, own=own, noncontiguous=noncontiguous,
                       autograd=autograd, rotate=rotate, mask_kind=mask)
        print(json.dumps(result))
