"""DeepInfer A3 full-row Prefill through bounded, dense 128-key pages."""

import os

import torch


_PAGE = 128
_CHUNK_ROWS = 64
_MIN_Q = 512
_AUDIT = os.environ.get("DEEPINFER_TASK18_PACKED_PREFILL_AUDIT") == "1"
_AUDIT_COUNT = 0


def packed_dense_attention(query, key, indices, scale, sink):
    """Run one dense band per selected page and merge FP32 normalizers."""
    ops = torch.ops._C_ascend
    rows, heads, dim = query.shape
    topk = indices.size(-1)
    pages_per_row = topk // _PAGE
    result = torch.empty_like(query)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    no_sink = torch.full((heads,), -1e30, dtype=torch.float32, device=query.device)
    options = dict(cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0,
                   ori_win_left=_PAGE-1, ori_win_right=0,
                   layout_q="TND", layout_kv="PA_BBND", topk_value_mode=1)

    for start in range(0, rows, _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, rows)
        active = end - start
        page_count = active * pages_per_row
        # Keep the original slot order, including repeated selected positions.
        pages = key.index_select(0, indices[start:end].reshape(-1).long()).view(-1, _PAGE, 1, dim)
        tiled_q = query[start:end].repeat_interleave(pages_per_row, dim=0)
        index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
        table = index[:page_count].view(-1, 1)
        used = torch.full((page_count,), _PAGE, dtype=torch.int32, device=query.device)
        meta = ops.npu_sparse_flash_mla_metadata(
            heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=used, batch_size=page_count,
            max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
        )
        output, stats = ops.npu_sparse_flash_mla(
            tiled_q, ori_kv=pages, ori_block_table=table, cu_seqlens_q=index, seqused_ori_kv=used,
            sinks=no_sink, metadata=meta, softmax_scale=scale, return_softmax_lse=True, **options,
        )
        stats = stats.reshape(active, pages_per_row, heads).float()
        output = output.reshape(active, pages_per_row, heads, dim).float()
        one_lse = torch.logsumexp(stats, dim=1)
        total = one_lse if sink is None else torch.logaddexp(one_lse, sink)
        probability = torch.exp(stats - total[:, None, :])
        result[start:end].copy_((output * probability.unsqueeze(-1)).sum(dim=1))
        lse[start:end].copy_(one_lse)
    return result, lse


def prefill_packed_if_supported(query, key, indices, scale, sink, lengths, stock):
    """Keep the existing sparse entry for unsupported shapes and partial rows."""
    if (
        query.device.type not in ("npu", "privateuseone")
        or query.ndim != 3 or query.shape[0] < _MIN_Q or tuple(query.shape[1:]) != (64, 512)
        or key.ndim != 3 or key.shape[0] == 0 or tuple(key.shape[1:]) != (1, 512)
        or query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16
        or indices.ndim != 2 or tuple(indices.shape) != (query.shape[0], 640)
        or indices.dtype not in (torch.int32, torch.int64)
        or (sink is not None and (sink.dtype != torch.float32 or sink.shape != (64,)))
        or (lengths is not None and lengths.numel() != query.shape[0])
    ):
        return None
    full = ((indices >= 0) & (indices < key.shape[0])).all(dim=-1)
    if lengths is not None:
        full &= lengths.reshape(-1) >= indices.shape[-1]
    active = full.nonzero().reshape(-1)
    if active.numel() < 128:
        return None
    if active.numel() == query.shape[0]:
        result, lse = packed_dense_attention(query, key, indices, scale, sink)
        _record_packed_use(query.shape[0], active.numel())
        return result, lse

    rest = (~full).nonzero().reshape(-1)
    fast, fast_lse = packed_dense_attention(
        query.index_select(0, active), key, indices.index_select(0, active), scale, sink
    )
    slow, _, slow_lse = stock(
        query.index_select(0, rest), key, indices.index_select(0, rest).unsqueeze(1),
        sm_scale=scale, attn_sink=sink,
        topk_length=None if lengths is None else lengths.reshape(-1).index_select(0, rest),
    )
    result = torch.empty_like(query)
    lse = torch.empty(query.shape[:2], dtype=torch.float32, device=query.device)
    result.index_copy_(0, active, fast).index_copy_(0, rest, slow)
    lse.index_copy_(0, active, fast_lse).index_copy_(0, rest, slow_lse)
    _record_packed_use(query.shape[0], active.numel())
    return result, lse


def _record_packed_use(rows, packed_rows):
    global _AUDIT_COUNT
    if _AUDIT and _AUDIT_COUNT < 32:
        import logging
        logging.getLogger(__name__).info("DEEPINFER_PACKED_PREFILL rows=%d packed=%d", rows, packed_rows)
        _AUDIT_COUNT += 1
