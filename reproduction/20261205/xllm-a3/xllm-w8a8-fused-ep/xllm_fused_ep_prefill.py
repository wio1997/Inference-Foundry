"""Collective admission and bounded capacity for xLLM's eager Prefill."""

from functools import lru_cache
import os

import torch

from xllm_fused_ep_layout import prepare_dispatch, restore_dispatch


@lru_cache(maxsize=1)
def prepare_native_binding(path):
    torch.ops.load_library(path)
    torch.ops.task18_xllm_fused_ep.prepare()


@lru_cache(maxsize=8)
def report_prefill_routing(device, local_rows, dispatch_rows, tiles):
    print(f"TASK18_W8A8_FUSED_PREFILL device={device} local_rows={local_rows} "
          f"dispatch_rows={dispatch_rows} tiles={tiles}", flush=True)


def prefill_counts(metadata, dp_size, graph):
    """Select from rank-wide host metadata, including materialized dummy rows."""
    if graph:
        return None
    counts = tuple(getattr(metadata, "dp_execution_token_counts", ()))
    raw = tuple(getattr(metadata, "raw_dp_execution_token_counts", ()))
    modes = tuple(getattr(metadata, "dp_is_decode", ()))
    if not len(counts) == len(raw) == len(modes) == dp_size:
        return None
    if any(type(n) is not int or n <= 0 for n in counts):
        return None
    if any(type(r) is not int or not 0 <= r <= n for r, n in zip(raw, counts, strict=True)):
        return None
    if not any(r and not decode for r, decode in zip(raw, modes, strict=True)):
        return None
    return counts, raw


def source_tile_rows(hidden_size, topk):
    """Bound rows using the host tiler and communicator window from PR #2844."""
    configured = os.environ.get("HCCL_BUFFSIZE")
    mib = 1024 * 1024
    comm_mib = int(configured) if configured else 512
    tiling_mib = comm_mib if configured and comm_mib <= 65535 else 200
    row_bytes = topk * hidden_size
    window = comm_mib * mib
    dispatch = ((window // 3 + 511) // 512) * 512
    limit = min(
        512,
        (tiling_mib - 10) * mib // (3 * row_bytes),
        dispatch // row_bytes,
        (window - dispatch - 3 * mib) // (2 * row_bytes),
        mib // (topk * 4),
    )
    if limit <= 0:
        raise RuntimeError("HCCL window cannot fit a fused EP source row")
    return limit


def tile_capacities(counts, live, tp_size, dispatch_rows, tile_rows, topk):
    """Compute a rank-wide upper bound from exactly the live source rows."""
    widths = [(n + tp_size - 1) // tp_size for n in counts]
    return [
        sum(max(0, min(n, rank * width + offset + min(tile_rows, width - offset))
                   - (rank * width + offset))
            for n, width in zip(live, widths, strict=True) if offset < width
            for rank in range(tp_size)) * topk
        for offset in range(0, dispatch_rows, tile_rows)
    ]


def run_prefill(moe, hidden, layout, counts, raw, group, native_dispatch=None):
    active = torch.arange(hidden.shape[0], device=hidden.device) < raw[moe.dp_rank]
    rows = prepare_dispatch(layout, hidden, None, active, moe._route_expert_rows)
    tile_rows = moe._task18_fused_tile_rows
    capacities = tile_capacities(
        counts, raw, moe.cfg.tp_size, layout.dispatch_tokens, tile_rows, moe.topk,
    )
    dispatch = torch.ops.task18_xllm_fused_ep.dispatch if native_dispatch is None else native_dispatch
    outputs = []
    for ordinal, offset in enumerate(range(0, layout.dispatch_tokens, tile_rows)):
        part = slice(offset, offset + tile_rows)
        mask = rows.active[part]
        capacity = capacities[ordinal]
        if capacity == 0:
            # The host sizes that made this tile empty are the same on all EP ranks.
            outputs.append(torch.zeros_like(rows.hidden[part]))
            continue
        result, _ = dispatch(
            rows.hidden[part], moe.experts_w13, moe.experts_w2, rows.ids[part],
            *moe._task18_fused_scales, rows.weights[part], mask,
            group, capacity, moe.cfg.swiglu_limit,
        )
        outputs.append(torch.where(mask.unsqueeze(1), result, 0))
    local_rows = layout.shard_tokens
    routed = torch.cat(outputs, dim=0)
    shard = routed[:local_rows]
    shard.add_(moe._shared_expert_output(rows.hidden[:local_rows]))
    result = restore_dispatch(layout, routed)
    if native_dispatch is None:
        report_prefill_routing(str(hidden.device), hidden.shape[0], layout.dispatch_tokens, len(capacities))
    return result
