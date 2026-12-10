"""Check whether the production FuseEP changes a token's output with shape or placement."""

from collections import Counter
from hashlib import sha256

import torch
import torch.distributed as dist
import torch_npu

from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD


SLOTS = EXPERTS // WORLD
HIDDEN = 5120
INTERMEDIATE = 2304
PROBE_CHANNELS = 64
SHORT_ROWS = 32


def packed_weights(layout, rank, device):
    expert = torch.tensor(layout[rank * SLOTS:(rank + 1) * SLOTS], dtype=torch.int32).reshape(-1, 1, 1)
    i = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, -1, 1)
    j = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, 1, -1)

    def block(seed):
        v = (expert * (seed + 17) + i * (seed + 3) + j * 13 + i * j * 3) % 63 - 31
        return v.to(device=device, dtype=torch.int8)

    w13 = torch.zeros((SLOTS, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    w2 = torch.zeros((SLOTS, INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    w13[:, :PROBE_CHANNELS, :PROBE_CHANNELS] = block(3)
    w13[:, :PROBE_CHANNELS, INTERMEDIATE:INTERMEDIATE + PROBE_CHANNELS] = block(11)
    w2[:, :PROBE_CHANNELS, :PROBE_CHANNELS] = block(19)
    w13 = torch_npu.npu_format_cast(w13, 29)
    w2 = torch_npu.npu_format_cast(w2, 29)
    assert all(torch_npu.get_npu_format(tensor) == 29 for tensor in (w13, w2))

    def bit_scales(columns):
        scale = (1 + (expert.reshape(-1, 1) + torch.arange(columns).reshape(1, -1)) % 3).float() / 128
        return scale.view(torch.int32).to(device=device, dtype=torch.int64).flatten()

    return [w13], [w2], [bit_scales(2 * INTERMEDIATE)], [bit_scales(HIDDEN)]


def compare_values(before, after):
    assert before.shape == after.shape and before.dtype == after.dtype == torch.bfloat16
    diff = (before.float() - after.float()).abs()
    nz = int(torch.count_nonzero(diff))
    return {"max_absolute_error": float(diff.max()), "mean_absolute_error": float(diff.mean()),
            "different_elements": nz, "elements": diff.numel(),
            "different_rows": int(torch.count_nonzero(diff.max(dim=1).values))}


def compare(case, rank, name, device, restore):
    records = case["ranks"]
    before, after = (case[k] for k in ("logical_placement_before", "logical_placement_after"))
    assert Counter(before) == Counter(after) and len(records) == WORLD
    rows = records[rank]["source_rows"]
    assert rows == records[rank]["active_rows"] and rows > SHORT_ROWS
    original, alternative = [], []
    for record in records:
        ids, old = restore(record["histogram"], before, rows)
        other_ids, new = restore(record["candidate_histogram"], after, rows)
        assert ids == other_ids
        original.append(old)
        alternative.append(new)
    capacity = max(row["capacity"] for row in records)
    features = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, -1)
    tokens = torch.arange(rows, dtype=torch.int32).reshape(-1, 1)
    signals = ((tokens * 27 + features * 11 + rank * 31 + tokens * features) % 127 - 63).float() / 64
    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    x[:, :PROBE_CHANNELS] = signals.to(device=device, dtype=torch.bfloat16)
    r = torch.arange(rows, dtype=torch.int32).reshape(-1, 1)
    k = torch.arange(TOP_K, dtype=torch.int32).reshape(1, -1)
    weights = ((r * 3 + k * 7 + rank) % 15 + 1).float()
    probs = (weights / weights.sum(dim=-1, keepdim=True)).to(device)
    active = torch.ones(rows, dtype=torch.bool, device=device)

    def evaluate(layout, routes):
        w13, w2, s13, s2 = packed_weights(layout, rank, device)
        indices = torch.tensor(routes[rank], dtype=torch.int32, device=device)
        snapshots = []
        for n in (rows, SHORT_ROWS, SHORT_ROWS):
            expected = Counter(slot for sender in routes for token in sender[:n] for slot in token)
            expected = [expected[slot] for slot in range(rank * SLOTS, (rank + 1) * SLOTS)]
            out = torch.zeros((n, HIDDEN), dtype=torch.bfloat16, device=device)
            counts = torch.empty(SLOTS, dtype=torch.int32, device=device)
            dist.barrier()
            torch.ops.sglang_dsv41_fused.dispatch(
                x[:n], w13, w2, indices[:n], s13, s2, probs[:n], name,
                capacity, 10.0, WORLD, active[:n], out, counts,
            )
            torch.npu.synchronize()
            assert counts.cpu().tolist() == expected
            snapshot = out[:SHORT_ROWS, :PROBE_CHANNELS].cpu()
            assert torch.isfinite(snapshot).all() and bool(snapshot.count_nonzero())
            assert not torch.equal(snapshot[0], snapshot[1])
            assert not out[:, PROBE_CHANNELS:].count_nonzero().item()
            snapshots.append(snapshot)
        return snapshots

    a_full, a_short, a_repeat = evaluate(before, original)
    b_full, b_short, b_repeat = evaluate(after, alternative)
    digests = {key: sha256(value.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
               for key, value in zip(("old_full", "old_short", "old_repeat", "new_full", "new_short", "new_repeat"),
                                     (a_full, a_short, a_repeat, b_full, b_short, b_repeat))}
    return {"rank": rank, "rows": rows, "short_rows": SHORT_ROWS, "capacity": capacity, "output_sha256": digests,
            "comparisons": {
                "stock_repeat": compare_values(a_short, a_repeat),
                "moved_repeat": compare_values(b_short, b_repeat),
                "stock_batch_shape": compare_values(a_full, a_short),
                "moved_batch_shape": compare_values(b_full, b_short),
                "placement_full": compare_values(a_full, b_full),
                "placement_short": compare_values(a_short, b_short),
            }}
