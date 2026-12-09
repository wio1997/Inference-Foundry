"""DeepInfer A3 full-row Prefill through bounded, dense 128-key pages."""

import os

import torch
import triton
import triton.language as tl


_PAGE = 128
_CHUNK_ROWS = 64
_MIN_Q = 512
_AUDIT = os.environ.get("DEEPINFER_TASK18_PACKED_PREFILL_AUDIT") == "1"
_AUDIT_COUNT = 0


@triton.jit
def _merge_packed_pages(values, stats, real_page, sink, output, lse,
                        heads: tl.constexpr, dim: tl.constexpr, pages: tl.constexpr,
                        page_tile: tl.constexpr, head_tile: tl.constexpr, with_sink: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1) * head_tile + tl.arange(0, head_tile)
    feat = tl.arange(0, dim)
    p = tl.arange(0, page_tile)
    page = row * pages + p
    valid = tl.load(real_page + page, p < pages, other=0) != 0
    scores = tl.load(stats + page[:, None] * heads + h[None, :],
                     valid[:, None], other=-float("inf")).to(tl.float32)
    nonempty = tl.sum(valid.to(tl.int32), axis=0) > 0
    max_page = tl.max(scores, axis=0)
    stable_max = tl.where(nonempty, max_page, 0.0)
    page_lse = stable_max + tl.log(tl.sum(tl.exp(scores - stable_max[None, :]), axis=0))
    if with_sink:
        sink_value = tl.load(sink + h).to(tl.float32)
        top = tl.maximum(tl.where(nonempty, page_lse, 0.0), sink_value)
        norm = top + tl.log(tl.exp(page_lse - top) + tl.exp(sink_value - top))
    else:
        norm = page_lse
    norm = tl.where(nonempty, norm, 0.0)
    out = tl.full((head_tile, dim), 0, tl.float32)
    for i in tl.static_range(0, pages):
        slot = row * pages + i
        present = tl.load(real_page + slot) != 0
        score = tl.load(stats + slot * heads + h, present, other=-float("inf")).to(tl.float32)
        weight = tl.exp(score - norm)
        base = (slot * heads + h) * dim
        v = tl.load(values + base[:, None] + feat[None, :], present, other=0).to(tl.float32)
        out += v * weight[:, None]
    tl.store(output + ((row * heads + h) * dim)[:, None] + feat[None, :], out)
    tl.store(lse + row * heads + h, tl.where(nonempty, page_lse, float("inf")))


def packed_dense_attention(query, key, indices, scale, sink, lengths):
    """Compact valid keys within static pages on device and merge FP32 normalizers."""
    ops = torch.ops._C_ascend
    rows, heads, dim = query.shape
    topk = indices.size(-1)
    pages_per_row = topk // _PAGE
    result = torch.empty_like(query)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    no_sink = torch.full((heads,), -1e30, dtype=torch.float32, device=query.device)
    offsets = torch.arange(topk, dtype=torch.int32, device=query.device)
    page_offsets = torch.arange(_PAGE, dtype=torch.int32, device=query.device)
    options = dict(cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0,
                   ori_win_left=_PAGE-1, ori_win_right=0,
                   layout_q="TND", layout_kv="PA_BBND", topk_value_mode=1)

    metadata_for_page_count = {}
    for start in range(0, rows, _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, rows)
        active = end - start
        page_count = active * pages_per_row
        selected = indices[start:end]
        valid = (selected >= 0) & (selected < key.shape[0])
        if lengths is not None:
            valid &= offsets < lengths[start:end, None]
        selected = selected.view(active, pages_per_row, _PAGE)
        valid = valid.view_as(selected)
        # Prefix counts preserve ordering and repeated selected positions.
        # The permutation and native page lengths stay on the device.
        prefix = valid.cumsum(dim=-1, dtype=torch.int32)
        used = prefix[..., -1:]
        positions = torch.where(valid, prefix - 1, used + page_offsets - prefix)
        packed = torch.zeros_like(selected).scatter_(
            -1, positions.long(), selected.masked_fill(~valid, 0)
        )
        pages = key.index_select(0, packed.reshape(-1).long()).view(-1, _PAGE, 1, dim)
        tiled_q = query[start:end].repeat_interleave(pages_per_row, dim=0)
        index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
        table = index[:page_count].view(-1, 1)
        has_keys = used.squeeze(-1) > 0
        # Empty native pages receive one safe placeholder. Their logits and
        # output are discarded before computing the per-query normalizer.
        native_lengths = used.squeeze(-1).reshape(-1).clamp_min(1)
        # The probe gives every dense page one KV block in the schedule.
        # The attention kernel still receives each page's actual length.
        meta = metadata_for_page_count.get(page_count)
        if meta is None:
            planning_lengths = torch.full_like(native_lengths, _PAGE)
            meta = ops.npu_sparse_flash_mla_metadata(
                heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=planning_lengths, batch_size=page_count,
                max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
            )
            metadata_for_page_count[page_count] = meta
        output, stats = ops.npu_sparse_flash_mla(
            tiled_q, ori_kv=pages, ori_block_table=table, cu_seqlens_q=index, seqused_ori_kv=native_lengths,
            sinks=no_sink, metadata=meta, softmax_scale=scale, return_softmax_lse=True, **options,
        )
        if result.is_contiguous() and (sink is None or sink.is_contiguous()):
            _merge_packed_pages[(active, heads // 4)](
                output.contiguous(), stats.contiguous(), has_keys.contiguous(),
                stats if sink is None else sink, result[start:end], lse[start:end],
                heads, dim, pages_per_row, triton.next_power_of_2(pages_per_row),
                4, sink is not None,
            )
            continue
        stats = stats.reshape(active, pages_per_row, heads).float()
        output = output.reshape(active, pages_per_row, heads, dim).float()
        stats.masked_fill_(~has_keys.unsqueeze(-1), float("-inf"))
        output.masked_fill_(~has_keys[..., None, None], 0)
        row_has_keys = has_keys.any(dim=1, keepdim=True)
        one_lse = torch.logsumexp(stats, dim=1)
        total = one_lse if sink is None else torch.logaddexp(one_lse, sink)
        total = total.masked_fill(~row_has_keys, 0)
        probability = torch.exp(stats - total[:, None, :])
        result[start:end].copy_((output * probability.unsqueeze(-1)).sum(dim=1))
        lse[start:end].copy_(one_lse.masked_fill(~row_has_keys, float("inf")))
    return result, lse


def prefill_packed_if_supported(query, key, indices, scale, sink, lengths):
    """Keep the existing sparse entry for unsupported shapes."""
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
    if lengths is not None:
        lengths = lengths.reshape(-1)
    result = packed_dense_attention(query, key, indices, scale, sink, lengths)
    _record_packed_use(query.shape[0], query.shape[0])
    return result


def _record_packed_use(rows, packed_rows):
    global _AUDIT_COUNT
    if _AUDIT and _AUDIT_COUNT < 32:
        import logging
        logging.getLogger(__name__).info("DEEPINFER_PACKED_PREFILL rows=%d packed=%d", rows, packed_rows)
        _AUDIT_COUNT += 1
