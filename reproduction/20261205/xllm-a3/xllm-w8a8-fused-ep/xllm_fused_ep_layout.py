"""Prepare unique attention-TP source rows for the W8A8 fused EP call."""

from dataclasses import dataclass

import torch


def fused_scale_bits(scale):
    """Encode the existing channels in the native INT64 scale slots."""
    host = scale.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return (host.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).flatten().to(scale.device)


@dataclass(frozen=True)
class DispatchRows:
    hidden: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    active: torch.Tensor


def prepare_dispatch(layout, hidden, token_ids, active_mask, router):
    """Route only the rows owned by this attention TP rank."""
    if active_mask.dtype != torch.bool or active_mask.shape != (hidden.shape[0],):
        raise ValueError("Expected a live-row mask for every local execution row")
    if active_mask.device != hidden.device:
        raise ValueError("Live-row mask must share the activation device")
    if token_ids is not None and token_ids.shape != active_mask.shape:
        raise ValueError("Hash-router input must describe the same local rows")
    local = layout.shard(hidden)
    active = layout.pad_dispatch(layout.shard(active_mask))
    local_tokens = layout.shard(token_ids) if token_ids is not None else None
    weights, ids = router(local, local_tokens)
    ids = layout.pad_dispatch(ids.to(torch.int32)).clone()
    weights = layout.pad_dispatch(weights.to(torch.float32))
    return DispatchRows(layout.pad_dispatch(local), ids, weights, active)


def restore_dispatch(layout, output):
    if output.ndim != 2 or output.shape[0] != layout.dispatch_tokens:
        raise ValueError("Fused output must cover the full EP dispatch extent")
    return layout.gather(output[:layout.shard_tokens])


def merge_routed_and_shared(moe, layout, rows, routed):
    local = layout.shard_tokens
    routed[:local].add_(moe._shared_expert_output(rows.hidden[:local]))
    return restore_dispatch(layout, routed)
