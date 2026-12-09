"""Validate padding, inactive rows, count accumulation and the CP capacity bound."""

from itertools import product
from types import SimpleNamespace
import torch

from moe_native_w8_prefill import NativeW8PrefillLayer


def maximum_cp_mirror_rows(tokens, sequences, cp_size):
    quantum = 2 * cp_size
    shapes = []
    for residues in product(range(quantum), repeat=sequences):
        remainder = sum(residues)
        if remainder <= tokens:
            # Redistributing whole quanta among sequences preserves their total
            # mirrored length. The residues determine additional padding.
            shapes.append(2 * ((tokens - remainder) // quantum + sum(bool(r) for r in residues)))
    return max(shapes)


def test_cpu():
    assert maximum_cp_mirror_rows(8192, 4, 4) == 2054
    assert maximum_cp_mirror_rows(8192, 4, 4) <= 2080
    calls = []

    def native(x, ids, probs, w13, w2, buffer, *, x_active_mask, **kwargs):
        assert kwargs["activation_clamp"] == 10.0
        active = x_active_mask.bool()
        assert not ids[~active].any()
        calls.append((x.clone(), ids.clone(), probs.clone(), active.clone()))
        routed = x.float() + ids[:, :1]
        routed[~active] = torch.nan
        return routed, torch.bincount(ids[active].view(-1).long(), minlength=9).long()

    owner = SimpleNamespace(
        capacity=4, forward=native, buffer=object(),
        activations=torch.zeros(4, 2), ids=torch.zeros(4, 1, dtype=torch.int32),
        weights=torch.zeros(4, 1), active=torch.zeros(4, dtype=torch.bool),
    )
    layer = NativeW8PrefillLayer(owner, [], [], [], [])
    x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    ids = torch.tensor([[3], [5], [8], [4]], dtype=torch.int64)
    probs = torch.ones(4, 1)
    count = torch.zeros(9, dtype=torch.int32)
    saved = ids.clone()

    valid = torch.tensor([True, False, True, True])
    first = layer(x, ids, probs, valid, count)
    assert torch.equal(first[valid], x[valid] + ids[valid])
    assert torch.equal(first[~valid], torch.zeros_like(first[~valid]))
    assert torch.equal(ids, saved)
    assert count.sum().item() == 3 and count[5].item() == 0
    second = layer(x[:1], ids[:1], probs[:1], None, count)
    assert torch.equal(second, x[:1] + ids[:1]) and count[3].item() == 2
    last_in, last_ids, last_probs, last_active = calls[-1]
    assert last_active.tolist() == [True, False, False, False]
    assert not any(t[1:].any() for t in (last_in, last_ids, last_probs))
    empty = layer(x[:0], ids[:0], probs[:0], valid[:0], count)
    assert empty.shape == (0, 2) and not calls[-1][3].any() and count.sum().item() == 4
    try:
        layer(torch.zeros(5, 2), ids, probs, None, count)
    except ValueError:
        pass
    else:
        raise AssertionError("Capacity violation reached the native call")
    assert len(calls) == 3
    print("CP bound 2054, masked output/counts, reused padding, empty rank and overflow all verified")


if __name__ == "__main__":
    test_cpu()
