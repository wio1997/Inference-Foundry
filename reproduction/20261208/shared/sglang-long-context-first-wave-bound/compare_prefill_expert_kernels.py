"""Compare the two EP16 providers on one measured 2,048-row routing fixture."""

from collections import Counter
from statistics import median

import torch
import torch.distributed as dist

from probe_fuseep_placement_numerics import HIDDEN, INTERMEDIATE, PROBE_CHANNELS, SLOTS, packed_weights
from probe_native_tail_moe_repeat import provider
from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD


ROWS = 2048
RTOL = 0.045
ATOL = 0.04


def compare(case, rank, comm_name, device, restore):
    api = provider()
    placement = case["logical_placement_before"]
    records = case["ranks"]
    assert case["batch_tokens"] == [8192] * 4
    assert len(placement) == EXPERTS and len(records) == WORLD
    assert all(r["active_rows"] == r["source_rows"] == ROWS for r in records)
    routes = [restore(record["histogram"], placement, ROWS)[1] for record in records]
    total = Counter(slot for sender in routes for tokens in sender for slot in tokens)
    expected = [total[slot] for slot in range(rank * SLOTS, (rank + 1) * SLOTS)]
    capacity = max(row["capacity"] for row in records)
    assert max(sum(total[slot] for slot in range(owner, owner + SLOTS))
               for owner in range(0, EXPERTS, SLOTS)) <= capacity

    weights = packed_weights(placement, rank, device)
    w13, w2, s13, s2 = (bank[0] for bank in weights)
    banks = list(w13.unbind()), list(w2.unbind())
    scales = [list(value.reshape(SLOTS, -1).unbind()) for value in (s13, s2)]
    ids = torch.tensor(routes[rank], dtype=torch.int32, device=device)
    tokens = torch.arange(ROWS, dtype=torch.int32).reshape(-1, 1)
    channels = torch.arange(PROBE_CHANNELS, dtype=torch.int32).reshape(1, -1)
    signals = ((tokens * 27 + channels * 11 + rank * 31 + tokens * channels) % 127 - 63).float() / 64
    x = torch.zeros((ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
    x[:, :PROBE_CHANNELS] = signals.to(device=device, dtype=torch.bfloat16)
    raw = ((tokens * 3 + torch.arange(TOP_K).reshape(1, -1) * 7 + rank) % 15 + 1).float()
    probabilities = (raw / raw.sum(dim=-1, keepdim=True)).to(device)
    fuse_mask = torch.ones(ROWS, dtype=torch.bool, device=device)
    native_mask = fuse_mask.to(torch.int8)
    output = torch.zeros_like(x)
    counts = torch.empty(SLOTS, dtype=torch.int32, device=device)
    ready = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(ready)
    assert ready.item() == WORLD
    context = api.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, ROWS, TOP_K, HIDDEN, INTERMEDIATE,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
    )

    def incumbent():
        torch.ops.sglang_dsv41_fused.dispatch(
            x, *weights[:2], ids, *weights[2:], probabilities, comm_name,
            capacity, 10.0, WORLD, fuse_mask, output, counts,
        )
        return output, counts

    def native():
        return api.mega_moe(x, ids.clone(), probabilities, *banks, context,
                            l1_weights_sf=scales[0], l2_weights_sf=scales[1],
                            x_active_mask=native_mask, activation_clamp=10.0)

    try:
        dist.barrier()
        reference, ref_counts = incumbent()
        candidate, new_counts = native()
        torch.npu.synchronize()
        reference = reference.float()
        candidate = candidate.float()
        difference = (reference - candidate).abs()
        check = {
            "reference_counts_exact": ref_counts.cpu().reshape(-1).tolist() == expected,
            "native_counts_exact": new_counts.cpu().reshape(-1).tolist() == expected,
            "max_absolute_error": float(difference.max().item()),
            "values_outside_tolerance": int((~torch.isclose(reference, candidate, rtol=RTOL, atol=ATOL)).sum().item()),
        }
        # Use identical inputs and a common device stream. Alternate order,
        # keeping the synchronization barrier outside every timed invocation.
        arms = [("legacy", incumbent), ("native", native)]
        times = {name: [] for name, _ in arms}
        for sample in range(12):
            for name, invoke in (arms if sample % 2 == 0 else reversed(arms)):
                before = torch.npu.Event(enable_timing=True)
                after = torch.npu.Event(enable_timing=True)
                dist.barrier()
                torch.npu.synchronize()
                before.record()
                invoke()
                after.record()
                after.synchronize()
                if sample >= 2:
                    times[name].append(before.elapsed_time(after))
        return {"rank": rank, "source_rows": ROWS, "capacity": capacity, "received_routes": sum(expected),
                "check": check, "tolerance": {"rtol": RTOL, "atol": ATOL}, "stream_ms": times,
                "stream_median_ms": {name: median(values) for name, values in times.items()}}
    finally:
        dist.barrier()
        context.destroy()
