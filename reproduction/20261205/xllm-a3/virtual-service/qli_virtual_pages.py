"""Bounded A3 QLI virtual-page candidate reuse for consecutive C1 prefill."""

import json
import os
from pathlib import Path
from dataclasses import dataclass
import torch


PAGE_ROWS = 16
SOURCE_PAGE_ROWS = 128
CANDIDATE_ROWS = 8
GROUP_ROWS = 4
TOPK = 512


@dataclass
class VirtualPages:
    physical: torch.Tensor
    logical: torch.Tensor
    virtual_candidates: torch.Tensor
    used_keys: torch.Tensor
    cu_query: torch.Tensor
    group_capacity: int


def virtual_pages(candidate, block_table, end):
    rows, _, width = candidate.shape
    assert rows % GROUP_ROWS == 0 and candidate.shape[1] == 1
    assert isinstance(end, int) and end >= rows
    pages = (end + PAGE_ROWS - 1) // PAGE_ROWS
    groups = rows // GROUP_ROWS
    device = candidate.device
    group_ends = torch.arange(end - rows + GROUP_ROWS, end + 1, GROUP_ROWS, dtype=torch.int32, device=device)
    query_ends = (group_ends[:, None] + torch.arange(1-GROUP_ROWS, 1, dtype=torch.int32, device=device)).reshape(-1, 1)
    source = candidate[:, 0, :]
    present = (source >= 0) & (source * CANDIDATE_ROWS < query_ends)
    page_id = source.div(PAGE_ROWS // CANDIDATE_ROWS, rounding_mode="floor")
    hits = torch.where(present, page_id, pages).reshape(groups, GROUP_ROWS * width)
    bitmap = torch.zeros((groups, pages + 1), dtype=torch.int8, device=device)
    bitmap.scatter_(1, hits.long(), present.reshape(groups, GROUP_ROWS * width).to(torch.int8))

    # A native bottom-right causal mask uses the four consecutive query
    # coordinates. Keep the terminal pages even when their rows were not proposed.
    terminal = torch.stack(((group_ends - GROUP_ROWS) // PAGE_ROWS, (group_ends - 1) // PAGE_ROWS), dim=1)
    bitmap.scatter_(1, terminal.long(), 1)
    bitmap = bitmap[:, :pages]
    ranks = bitmap.cumsum(dim=-1, dtype=torch.int32)
    ordinals = (ranks - 1).gather(1, page_id.clamp(min=0, max=pages-1).reshape(groups, -1).long())
    mapped = ordinals.reshape(rows, width) * (PAGE_ROWS // CANDIDATE_ROWS) + source.remainder(PAGE_ROWS // CANDIDATE_ROWS)
    virtual_candidates = torch.where(present, mapped, -1).unsqueeze(1).contiguous()

    capacity = min(pages, GROUP_ROWS * width + terminal.size(1))
    ordered = torch.arange(pages, dtype=torch.int32, device=device).expand(groups, pages)
    place = torch.where(bitmap != 0, ranks - 1, capacity)
    values = torch.zeros((groups, capacity + 1), dtype=torch.int32, device=device)
    values.scatter_(1, place.long(), ordered)
    logical = values[:, :capacity].contiguous()

    # Refactor [P,128,1,D] into [P*8,16,1,D] without rearranging storage.
    factor = SOURCE_PAGE_ROWS // PAGE_ROWS
    physical = block_table.reshape(-1)[logical.div(factor, rounding_mode="floor").long()] * factor
    physical = (physical + logical.remainder(factor)).int()
    used_keys = (ranks[:, -1] - 1) * PAGE_ROWS + (group_ends - 1).remainder(PAGE_ROWS) + 1
    cu_query = torch.arange(0, rows+1, GROUP_ROWS, dtype=torch.int32, device=device)
    return VirtualPages(physical, logical, virtual_candidates, used_keys, cu_query, capacity)

_VIRTUAL_ENABLED = os.environ.get("SGLANG_QLI_VIRTUAL_PAGES") == "1"
_VIRTUAL_VERIFY = os.environ.get("SGLANG_QLI_VIRTUAL_PAGES_VERIFY") == "1"
_RECEIPTS = os.environ.get("SGLANG_QLI_VIRTUAL_PAGES_RECEIPTS_DIR")
_RANK_RECEIPTS = {}


class VirtualPageReuse:
    """The QLI wrappers share one instance for the current forward."""

    def __init__(self):
        self.producer_ratio = None
        self.cached = None
        self.last_reused = False

    @property
    def verify(self):
        return _VIRTUAL_VERIFY

    def observe_source(self, ratio):
        # The upstream backend writes to the shared candidate buffer after
        # each producer, even when its identity and storage remain unchanged.
        self.producer_ratio = ratio
        self.cached = None

    def record_check(self, partition, equal):
        if not _RECEIPTS or partition.plan.global_end != 262144 or partition.plan.rank != 0:
            return
        rank = partition.tp_rank
        count = _RANK_RECEIPTS.get(rank, 0)
        if count >= 32 and equal:
            return
        event = {
            "rank": rank, "ratio": partition.plan.ratio, "rows": partition.plan.rows,
            "causal_end": partition.plan.causal_end, "reused": self.last_reused,
            "finalized_equal": equal,
        }
        with (Path(_RECEIPTS) / f"rank-{rank}.jsonl").open("a") as out:
            out.write(json.dumps(event) + "\n")
        _RANK_RECEIPTS[rank] = count + 1

    def score(self, partition, q, q_scale, weights, key, key_scale, table, candidates,
              candidate_blocks, candidate_block_size, topk):
        plan = partition.plan
        if (
            not _VIRTUAL_ENABLED or self.producer_ratio != 1 or plan.ratio != 1
            or plan.causal_end < 196608
            or (candidate_blocks, candidate_block_size, topk) != (2048, 8, 512)
            or candidates is None or tuple(candidates.shape) != (plan.total_rows, 1, candidate_blocks)
            or candidates.dtype != torch.int32 or not candidates.is_contiguous()
            or table.ndim != 2 or table.shape[0] != 1 or table.dtype != torch.int32
            or key.ndim != 4 or tuple(key.shape[1:]) != (SOURCE_PAGE_ROWS, 1, 128)
            or key.dtype != torch.int8 or not key.is_contiguous() or not key_scale.is_contiguous()
            or tuple(key_scale.shape) != (key.shape[0], SOURCE_PAGE_ROWS, 1, 1)
            or key_scale.dtype != torch.float16
        ):
            return None
        self.last_reused = (
            self.cached is not None and self.cached[0] is candidates and self.cached[1] is table
        )
        if not self.last_reused:
            state = virtual_pages(candidates[plan.start:plan.end], table, plan.causal_end)
            metadata = partition.bindings.qli_metadata(
                32, 1, 128, 512, 2, cu_seqlens_q=state.cu_query,
                seqused_k=state.used_keys, batch_size=plan.rows // GROUP_ROWS,
                max_seqlen_q=GROUP_ROWS, max_seqlen_k=state.group_capacity * PAGE_ROWS,
                layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
            )
            self.cached = (candidates, table, state, metadata)
        _, _, state, metadata = self.cached
        selected, _, _ = partition.bindings.qli(
            q.contiguous(), key.view(-1, PAGE_ROWS, 1, 128), weights.contiguous(),
            q_scale.contiguous(), key_scale.view(-1, PAGE_ROWS, 1), topk, 2,
            block_table=state.physical, metadata=metadata, candidate_mode=2,
            candidate_topk_blocks=candidate_blocks, candidate_block_size=candidate_block_size,
            candidate_topk_index=state.virtual_candidates, cu_seqlens_q=state.cu_query,
            seqused_k=state.used_keys, max_seqlen_q=GROUP_ROWS,
            layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
        )
        from sglang_qli_restore_virtual_indices import restore_virtual_indices
        return restore_virtual_indices(selected, state.logical)
