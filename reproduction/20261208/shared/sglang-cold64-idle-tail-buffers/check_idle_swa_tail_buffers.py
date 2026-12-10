"""Check the emitted router against the original on CPU with a native-call substitute."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def load_router(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {"RoutedExperts", "make_idle_tail_inputs"}
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {"torch": torch, "HIDDEN": 5120, "TOP_K": 6, "MAX_ROWS": 2048, "CLAMP": 10.0}
    exec(compile(tree, str(path), "exec"), scope)
    return scope


class CountTorchOps(TorchDispatchMode):
    def __init__(self):
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


class NativeSubstitute:
    def __init__(self, banks, context):
        self.banks = banks
        self.context = context
        self.calls = []

    def __call__(self, hidden, ids, probs, up, down, context, *, x_active_mask,
                 activation_clamp, l1_weights_sf, l2_weights_sf):
        assert (up, down, l1_weights_sf, l2_weights_sf) == self.banks
        assert context is self.context and activation_clamp == 10.0
        self.calls.append((hidden, ids, probs, x_active_mask))
        return hidden, None


def compare(original, emitted):
    old, new = load_router(original), load_router(emitted)
    context = object()
    banks = tuple(object() for _ in range(4))
    before_call, after_call = (NativeSubstitute(banks, context) for _ in range(2))
    before = old["RoutedExperts"](before_call, context, banks)
    empty = torch.empty((0, 5120), dtype=torch.bfloat16)
    fixed = new["make_idle_tail_inputs"](empty)
    after = new["RoutedExperts"](after_call, context, banks, fixed)
    after_peer_layer = new["RoutedExperts"](after_call, context, banks, fixed)
    assert [v.dtype for v in fixed] == [torch.bfloat16, torch.int32, torch.float32, torch.int8]
    assert [tuple(v.shape) for v in fixed] == [(32, 5120), (32, 6), (32, 6), (32,)]
    assert all(v.is_contiguous() and torch.count_nonzero(v).item() == 0 for v in fixed)
    report = []

    def check_case(rows, dispatch_rows, idle):
        hidden = torch.full((rows, 5120), 1, dtype=torch.bfloat16)
        ids = torch.ones((rows, 6), dtype=torch.int64)
        weights = torch.full((rows, 6), .125, dtype=torch.bfloat16)
        weights[::2] = 0
        topk = SimpleNamespace(topk_ids=ids, topk_weights=weights)
        with CountTorchOps() as old_count:
            a = before(hidden, topk, dispatch_rows=dispatch_rows)
        with CountTorchOps() as new_count:
            b = after.forward_idle_replay_tail(hidden) if idle else after(
                hidden, topk, dispatch_rows=dispatch_rows
            )
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        assert len(before_call.calls) == len(after_call.calls)
        for left, right in zip(before_call.calls[-1], after_call.calls[-1]):
            assert torch.equal(left, right) and left.dtype == right.dtype
            assert left.shape == right.shape and right.is_contiguous()
        if idle:
            assert all(x is y for x, y in zip(after_call.calls[-1], fixed))
            assert sum(new_count.counts.values()) < sum(old_count.counts.values())
        else:
            assert old_count.counts == new_count.counts
        report.append({
            "local_rows": rows, "dispatch_rows": dispatch_rows, "idle_buffer_dispatch": idle,
            "old_torch_ops": sum(old_count.counts.values()),
            "new_torch_ops": sum(new_count.counts.values()),
        })

    for rows, common, idle in ((0, 32, True), (0, 32, True), (1, 32, False), (31, 32, False),
                               (32, 32, False), (20, None, False), (0, 4, False)):
        check_case(rows, common, idle)
    after_peer_layer.forward_idle_replay_tail(empty)
    assert all(x is y for x, y in zip(after_call.calls[-1], fixed))
    return {
        "scope": "Real PyTorch CPU constructs and compares native call arguments. "
                 "The substitution records collective calls; NPU speed and quality require a device run.",
        "cases": report, "shared_storage_bytes": sum(v.numel() * v.element_size() for v in fixed),
        "same_buffers_across_calls_and_layers": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("emitted", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.emitted), indent=2))
