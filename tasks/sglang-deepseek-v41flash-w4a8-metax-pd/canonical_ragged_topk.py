"""Diagnostic replacement for ragged Top-K with stable selection and order."""

import torch


def canonical_ragged_topk(scores, seq_lens, *, out_offsets, out_indices, row_starts=None):
    if scores.shape[0] == 0:
        return
    width = scores.shape[1]
    take = min(width, out_indices.shape[1])
    out_indices.fill_(-1)
    if take == 0:
        return
    columns = torch.arange(width, dtype=torch.int32, device=scores.device)
    # Cap temporary score and mask allocations independently of the input length.
    rows_per_tile = max(1, (1 << 20) // width)
    if row_starts is None:
        row_starts = torch.zeros_like(seq_lens)
    for start in range(0, scores.shape[0], rows_per_tile):
        tile = slice(start, start + rows_per_tile)
        first = row_starts[tile, None]
        visible = (columns[None, :] >= first) & (columns[None, :] < first + seq_lens[tile, None])
        valid_scores = scores[tile].masked_fill(~visible, -torch.inf)
        cutoff = valid_scores.topk(take, sorted=False).values.amin(dim=-1, keepdim=True)
        above = (valid_scores > cutoff) & visible
        tied = (valid_scores == cutoff) & visible
        remaining = take - above.sum(dim=-1, keepdim=True)
        keep = above | (tied & (tied.cumsum(dim=-1, dtype=torch.int32) <= remaining))
        # Select and order those positions using unique integer keys.
        selected = torch.where(keep, columns, width).topk(take, largest=False, sorted=True).values
        mapped = selected - first + out_offsets[tile, None]
        out_indices[tile, :take] = torch.where(selected < width, mapped, -1).to(out_indices.dtype)
