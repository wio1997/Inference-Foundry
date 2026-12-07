"""Recompute only risky four-query groups in the original C1 logical layout."""

import torch


ROWS_PER_GROUP = 4
TOPK = 512


def selected_groups(risky_rows):
    if risky_rows.dtype != torch.bool or not risky_rows.numel() or risky_rows.numel() % ROWS_PER_GROUP:
        raise ValueError("Expected complete four-query groups")
    return [i for i, risky in enumerate(risky_rows.view(-1, ROWS_PER_GROUP).any(dim=1).cpu().tolist()) if risky]


def restore_original_groups(bindings, groups, causal_end, q, q_scale, weights, key, key_scale,
                            page_table, candidates, compact):
    """Keep all original logical positions for the subset requiring fallback."""
    rows, heads, head_dim = q.shape
    if rows % ROWS_PER_GROUP or compact.shape != (rows, 1, TOPK):
        raise ValueError("Unexpected original C1 request geometry")
    if not groups:
        return compact
    if groups != sorted(set(groups)) or groups[0] < 0 or groups[-1] >= rows // ROWS_PER_GROUP:
        raise ValueError("Fallback groups must be unique, in-order and in-range")
    if causal_end < rows or page_table.ndim != 2 or page_table.shape[0] != 1:
        raise ValueError("Fallback requires one complete original page table")

    positions = torch.tensor(groups, dtype=torch.long, device=q.device)
    group_count = len(groups)
    edges = [causal_end - rows + ROWS_PER_GROUP * (group + 1) for group in groups]
    used_keys = torch.tensor(edges, dtype=torch.int32, device=q.device)
    cu_query = torch.arange(group_count + 1, dtype=torch.int32, device=q.device) * ROWS_PER_GROUP

    def subset(value):
        grouped = value.reshape(-1, ROWS_PER_GROUP, *value.shape[1:])
        return grouped.index_select(0, positions).flatten(0, 1)

    metadata = bindings.qli_metadata(
        heads, 1, head_dim, TOPK, 2, cu_seqlens_q=cu_query, seqused_k=used_keys,
        batch_size=group_count, max_seqlen_q=ROWS_PER_GROUP, max_seqlen_k=edges[-1],
        layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    dense, _, _ = bindings.qli(
        subset(q), key, subset(weights), subset(q_scale), key_scale.squeeze(-1), TOPK, 2,
        block_table=page_table.expand(group_count, -1).contiguous(), metadata=metadata,
        candidate_mode=2, candidate_topk_blocks=candidates.size(-1), candidate_block_size=8,
        candidate_topk_index=subset(candidates), cu_seqlens_q=cu_query, seqused_k=used_keys,
        max_seqlen_q=ROWS_PER_GROUP, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    selection = compact.view(-1, ROWS_PER_GROUP, 1, TOPK)
    selection.index_copy_(0, positions, dense.view(group_count, ROWS_PER_GROUP, 1, TOPK))
    return compact
