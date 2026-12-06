"""Compact selected QLI key blocks across the four queries in a Cube tile."""

import torch


def compact_candidate_blocks(
    candidate_blocks: torch.Tensor,
    visible_keys: torch.Tensor,
    key_count: int,
    block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sorted original block IDs, a four-query membership mask and block counts.

    Rows belong to consecutive four-query groups. Pad IDs are -1. A block
    reaches a query only when its membership bit is set and the key is below
    that query's original causal end.
    """
    queries_per_group = 4
    row_count, candidates_per_row = candidate_blocks.shape
    if row_count % queries_per_group:
        raise ValueError("QLI Cube groups require a multiple of four query rows")
    if visible_keys.shape != (row_count,):
        raise ValueError("Expected one visible-key boundary per query")
    block_count = (key_count + block_size - 1) // block_size
    width = queries_per_group * candidates_per_row
    blocks = candidate_blocks.to(torch.int32).reshape(-1, queries_per_group, candidates_per_row)
    visible = visible_keys.to(torch.int32).reshape(-1, queries_per_group, 1)
    device = blocks.device
    lanes = torch.arange(queries_per_group, dtype=torch.int32, device=device)[None, :, None]
    valid = (blocks >= 0) & (blocks < block_count) & (blocks * block_size < visible)
    sentinel = block_count * queries_per_group
    entry = torch.where(valid, blocks * queries_per_group + lanes, sentinel).view(-1, width)
    ordered = entry.sort(dim=-1).values
    block_ids = ordered // queries_per_group
    in_range = ordered < sentinel

    block_start = in_range.clone()
    block_start[:, 1:] &= block_ids[:, 1:] != block_ids[:, :-1]
    pair_start = in_range.clone()
    pair_start[:, 1:] &= ordered[:, 1:] != ordered[:, :-1]
    slot = block_start.cumsum(dim=-1, dtype=torch.int32) - 1

    index_out = torch.full((blocks.size(0), width + 1), -1, dtype=torch.int32, device=device)
    index_out.scatter_(
        -1, torch.where(block_start, slot, width).long(), torch.where(block_start, block_ids, -1),
    )
    membership_out = torch.zeros_like(index_out)
    bit = 1 << (ordered % queries_per_group)
    membership_out.scatter_add_(
        -1, torch.where(pair_start, slot, width).long(), torch.where(pair_start, bit, 0),
    )
    return index_out[:, :width], membership_out[:, :width], slot[:, -1] + 1
