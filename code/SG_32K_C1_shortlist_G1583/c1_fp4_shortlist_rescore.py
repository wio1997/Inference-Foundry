"""Propose a compact C1 shortlist and score it with the deployed FP4 kernel."""

import torch
import torch.nn.functional as F

from c1_compact_matrix_f32 import score as matrix_score


def rescore(score_paged, q, weights, req, req_table, lengths, packed,
            blocks, capacity, block_size, shortlist):
    logits = matrix_score(q, weights, req, req_table, lengths, packed, blocks, capacity,
                          block_size, 'bf16_input_fp32_output')
    top = logits.topk(min(shortlist, logits.shape[1]), dim=-1, sorted=False)
    logical = blocks.gather(1, top.indices // block_size) * block_size + top.indices % block_size
    valid = torch.isfinite(top.values)
    req_rows = req.clamp(0, req_table.shape[0] - 1).long()[:, None]
    slots = req_table[req_rows, logical.masked_fill(~valid, 0)].masked_fill(~valid, 0).contiguous()
    rows, width = slots.shape
    virtual_req = torch.arange(rows, dtype=req.dtype, device=req.device)
    virtual_lengths = torch.where(lengths > 0, width, 0).to(lengths.dtype)
    exact = score_paged(q, weights, virtual_req, slots, virtual_lengths, packed, packed.shape[1] // 68, width, 1)
    # Preserve the original flattened block coordinates for the final top-k,
    # including the tie behavior at the original input width.
    return torch.full_like(logits, -torch.inf).scatter_(1, top.indices, exact.masked_fill(~valid, -torch.inf))


def select(score_paged, q, weights, req, req_table, lengths, packed,
           blocks, capacity, k, block_size, shortlist):
    if not capacity or not blocks.shape[1]:
        return torch.full((req.shape[0], k), -1, dtype=torch.int64, device=req.device)
    scores = rescore(score_paged, q, weights, req, req_table, lengths, packed, blocks, capacity, block_size, shortlist)
    top = scores.topk(min(k, scores.shape[1]), dim=-1, sorted=False)
    selected = blocks.gather(1, top.indices // block_size).long() * block_size + top.indices % block_size
    return F.pad(selected.masked_fill(top.values == -torch.inf, -1), (0, k - selected.shape[1]), value=-1)
