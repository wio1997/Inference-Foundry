"""Diagnostic paged and sparse-table Top-K entry points for the Decode worker."""

import torch


def _write_canonical_pages(scores, lengths, pages, page_size, out_pages, out_raw=None):
    if pages is None:
        canonical_ragged_topk(scores, lengths, out_offsets=torch.zeros_like(lengths), out_indices=out_pages)
        if out_raw is not None and out_raw is not out_pages:
            out_raw.copy_(out_pages)
        return
    if pages.shape[-1] == 0:
        out_pages.fill_(-1)
        if out_raw is not None:
            out_raw.fill_(-1)
        return
    raw = out_raw if out_raw is not None else torch.empty_like(out_pages)
    canonical_ragged_topk(scores, lengths, out_offsets=torch.zeros_like(lengths), out_indices=raw)
    nonnegative = raw.clamp_min(0)
    page = pages.gather(-1, (nonnegative // page_size).long())
    physical = page * page_size + nonnegative % page_size
    out_pages.copy_(torch.where(raw >= 0, physical, -1))


def canonical_paged_topk_v2(scores, seq_lens, page_tables, out_page_indices, page_size,
                            metadata, out_raw_indices=None):
    _write_canonical_pages(scores, seq_lens, page_tables, page_size, out_page_indices, out_raw_indices)


def canonical_sparse_topk(logits, valid_lens, blocks, out_indices):
    _write_canonical_pages(logits.to(torch.bfloat16), valid_lens, blocks, 8, out_indices)
