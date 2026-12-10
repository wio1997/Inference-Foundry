"""Check the native tail MoE for retained state across consecutive collectives."""

from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist

from probe_fuseep_placement_numerics import HIDDEN, INTERMEDIATE, PROBE_CHANNELS, SLOTS, compare_values, packed_weights
from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD


PROVIDER = "c5d01f53e6084680a804d672415aa88680617a8a89b90bc716dc0069cc44318a"
BINDING = "c660da77a66c10e0c2fbafaa0ad2f6509aaea41bb7b15fc0c2edf67127a8c944"


def provider():
    module = import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
    source = Path(module.__file__).resolve(strict=True)
    binding = source.parents[3] / "csrc/mc2/mega_moe.cpp"
    assert sha256(source.read_bytes()).hexdigest() == PROVIDER
    assert sha256(binding.read_bytes()).hexdigest() == BINDING
    return module


def compare(case, rank, _, device, restore):
    api = provider()
    placement = case["logical_placement_before"]
    ranks = case["ranks"]
    inherited = [restore(row["histogram"], placement, row["active_rows"])[1] for row in ranks]
    w13, w2, s13, s2 = (bank[0] for bank in packed_weights(placement, rank, device))
    banks = list(w13.unbind()), list(w2.unbind())
    scales = [list(t.reshape(SLOTS, -1).unbind()) for t in (s13, s2)]
    ready = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(ready)
    assert ready.item() == WORLD
    ctx = api.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, 2048, TOP_K, HIDDEN, INTERMEDIATE,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
    )

    replicas = defaultdict(list)
    for slot, logical in enumerate(placement):
        replicas[logical].append(slot)
    alternate = {slot: group[(i + 1) % len(group)] for group in replicas.values() for i, slot in enumerate(group)}

    def inputs(rows, active_ranks, seed, rotate=False):
        active = rank in active_ranks
        routes = [bank[seed:seed + rows] for bank in inherited]
        if rotate:
            routes = [[[alternate[slot] for slot in row] for row in rank_rows] for rank_rows in routes]
        ids = torch.tensor(routes[rank] if active else [[0] * TOP_K] * rows,
                           dtype=torch.int32, device=device)
        signal = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        probs = torch.zeros((rows, TOP_K), dtype=torch.float32, device=device)
        if active:
            x = torch.arange(rows).reshape(-1, 1)
            y = torch.arange(PROBE_CHANNELS).reshape(1, -1)
            signal[:, :PROBE_CHANNELS] = (((x * 17 + y * 31 + x * y + seed * 53 + rank * 13) % 125 - 62) / 64
                                           ).to(device=device, dtype=torch.bfloat16)
            w = ((x * 3 + torch.arange(TOP_K).reshape(1, -1) * 7 + rank) % 15 + 1).float()
            probs.copy_((w / w.sum(dim=-1, keepdim=True)).to(device))
        mask = torch.full((rows,), int(active), dtype=torch.int8, device=device)
        hist = Counter(e for sender in active_ranks for row in routes[sender] for e in row)
        expected = [hist[k] for k in range(rank * SLOTS, (rank + 1) * SLOTS)]
        return (signal, ids, probs, mask), expected

    sampled = inputs(32, range(4), 0)
    intervening = (
        inputs(32, range(16), 11),
        inputs(20, range(4, 8), 67),
        inputs(5, range(8, 16), 129),
    )

    def dispatch(values):
        x, ids, weights, mask = values
        out, counts = api.mega_moe(x, ids.clone(), weights, *banks, ctx,
                                   l1_weights_sf=scales[0], l2_weights_sf=scales[1],
                                   x_active_mask=mask, activation_clamp=10.0)
        sample = out[:, :PROBE_CHANNELS].masked_fill(~mask.bool()[:, None], 0)
        return sample.detach().clone(), counts.detach().clone()

    observed = [dispatch(sampled[0]), dispatch(sampled[0])]
    intervening_counts = []
    for values, expected in intervening:
        _, counts = dispatch(values)
        intervening_counts.append((counts, expected))
        observed.append(dispatch(sampled[0]))
    alternative = None
    if case.get("rotate_replicas"):
        values, rotated_expected = inputs(32, range(4), 0, rotate=True)
        alternative = dispatch(values)
    torch.npu.synchronize()
    output = []
    for counts, expected in intervening_counts:
        assert counts.cpu().reshape(-1).tolist() == expected
    for tensor, counts in observed:
        assert counts.cpu().reshape(-1).tolist() == sampled[1]
        output.append(tensor.cpu())
    assert all(torch.isfinite(t).all() for t in output)
    assert rank >= 4 or all(t.count_nonzero().item() for t in output)
    results = {
        tag: compare_values(output[0], tensor) for tag, tensor in zip(
            ("adjacent_same_input", "after_dense_32", "after_idle_20", "after_idle_5"), output[1:]
        )
    }
    rotation_counts = {}
    if alternative is not None:
        rotated_output, rotated_counts = alternative
        actual = rotated_counts.cpu().reshape(-1).tolist()
        rotation_counts = {"rotated_counts_match": actual == rotated_expected,
                           "rotated_counts_expected": rotated_expected, "rotated_counts_observed": actual}
        results["same_logical_routes_other_replicas"] = compare_values(output[0], rotated_output.cpu())
    dist.barrier()
    ctx.destroy()
    return {"rank": rank, "active_sender": rank < 4, "cases": results, **rotation_counts}
