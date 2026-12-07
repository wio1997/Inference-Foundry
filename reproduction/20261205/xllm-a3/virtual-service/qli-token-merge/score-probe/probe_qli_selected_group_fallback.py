"""Exercise native dense recomputation for a non-contiguous subset of C1 groups."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from qli_cutoff_guard import unsafe_score_rows
from qli_selected_group_fallback import restore_original_groups, selected_groups


def measure_cost(dense, cached, prepare_and_guard):
    variants = {"dense": dense, "guarded_cached": cached, "prepare_and_guard": prepare_and_guard}
    measurements = {name: [] for name in variants}
    for call in variants.values():
        call()
    torch.npu.synchronize()
    order = ("dense", "guarded_cached", "prepare_and_guard",
             "prepare_and_guard", "guarded_cached", "dense")
    for name in order * 3:
        start = torch.npu.Event(enable_timing=True)
        finish = torch.npu.Event(enable_timing=True)
        clock = perf_counter()
        start.record()
        output = variants[name]()
        finish.record()
        finish.synchronize()
        measurements[name].append({"device_ms": start.elapsed_time(finish),
                                   "wall_ms": 1000 * (perf_counter() - clock)})
        del output
    return {name: {"samples": len(samples),
                   **{field: median(row[field] for row in samples) for field in ("device_ms", "wall_ms")}}
            for name, samples in measurements.items()}


def verify(rows, end, width, measure=False):
    from a3_donor_bindings_g4 import make_bindings
    from probe_sglang_qli_virtual_pages import fixture, virtual_pages
    from sglang_qli_restore_virtual_indices import restore_virtual_indices

    op = make_bindings()
    rng = torch.Generator().manual_seed(660291)
    candidates, table = fixture(rows, end, width)
    candidates, table = candidates.npu(), table.npu()
    pages = table.size(1)
    q = torch.randint(-32, 33, (rows, 32, 128), dtype=torch.int8, generator=rng).npu()
    key = torch.randint(-32, 33, (pages, 128, 1, 128), dtype=torch.int8, generator=rng).npu()
    q_scale = (0.04 + torch.rand((rows, 32), generator=rng) * 0.01).half().npu()
    weights = (torch.randn((rows, 32), generator=rng) * 0.04).half().npu()
    key_scale = (0.04 + torch.rand((pages, 128, 1), generator=rng) * 0.01).half().npu()
    forced_groups = list(range(0, rows // 4, 113 if rows > 32 else 3))
    for group in forced_groups:
        # Keep other rows in the same group non-tied.
        weights[group * 4 + 1].zero_()
    state = virtual_pages(candidates, table, end)
    full_cu = torch.tensor([0, rows], device=q.device, dtype=torch.int32)
    full_used = torch.tensor([end], device=q.device, dtype=torch.int32)

    def bind(picks, cache, scale, blocks, offered, cu, used, max_q, max_k):
        meta = op.qli_metadata(
            32, 1, 128, picks, 2, cu_seqlens_q=cu, seqused_k=used, batch_size=used.numel(),
            max_seqlen_q=max_q, max_seqlen_k=max_k, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
        )
        def run():
            return op.qli(
                q, cache, weights, q_scale, scale, picks, 2, block_table=blocks, metadata=meta,
                candidate_mode=2, candidate_topk_index=offered, candidate_topk_blocks=width,
                candidate_block_size=8, cu_seqlens_q=cu, seqused_k=used, max_seqlen_q=max_q,
                layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
            )[0]

        return run

    def compact_call(layout):
        return bind(576, key.view(-1, 16, 1, 128), key_scale.view(-1, 16, 1), layout.physical,
                    layout.virtual_candidates, layout.cu_query, layout.used_keys, 4, layout.group_capacity * 16)

    def checked_compact(layout, call):
        indices = call()
        risks = selected_groups(unsafe_score_rows(indices))
        restored = restore_virtual_indices(indices[..., :512].contiguous(), layout.logical)
        return restore_original_groups(
            op, risks, end, q, q_scale, weights, key, key_scale.unsqueeze(-1), table, candidates, restored,
        )

    def prepare_and_guard():
        layout = virtual_pages(candidates, table, end)
        return checked_compact(layout, compact_call(layout))

    dense_call = bind(512, key, key_scale, table, candidates, full_cu, full_used, rows, end)
    wide_call = compact_call(state)
    dense = dense_call()
    wide = wide_call()
    groups = selected_groups(unsafe_score_rows(wide))
    if not set(forced_groups).issubset(groups) or len(groups) >= rows // 4:
        raise ValueError("The fixture needs both guarded and unguarded groups")
    compact = restore_virtual_indices(wide[..., :512].contiguous(), state.logical)
    canonical = dense.sort(dim=-1).values
    before = int((canonical == compact.sort(dim=-1).values).all(dim=-1).sum())
    merged = restore_original_groups(
        op, groups, end, q, q_scale, weights, key, key_scale.unsqueeze(-1), table, candidates, compact,
    )
    after = int((canonical == merged.sort(dim=-1).values).all(dim=-1).sum())
    result = {
        "rows": rows, "logical_key_end": end, "forced_tie_groups": len(forced_groups),
        "fallback_groups": len(groups), "recomputed_rows": 4 * len(groups),
        "same_sets_before": before, "same_sets_after": after,
        "mean_virtual_keys": float(state.used_keys.float().mean().cpu()),
    }
    if after != rows:
        print(json.dumps(result), flush=True)
        raise ValueError("Selected dense fallback did not preserve all original Top-K sets")
    if measure:
        result["timings"] = measure_cost(dense_call, lambda: checked_compact(state, wide_call), prepare_and_guard)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    import torch_npu  # noqa: F401
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--key-end", nargs="+", type=int, choices=(32768, 65536, 131072, 196608, 253952))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected one leased logical device")
    torch.npu.set_device(0)
    init_npu_backend()
    with torch.inference_mode():
        if args.key_end:
            for end in args.key_end:
                verify(2048, end, 2048, args.measure)
        else:
            verify(32, 17411, 128, args.measure)
            verify(2048, 253952, 2048, args.measure)
