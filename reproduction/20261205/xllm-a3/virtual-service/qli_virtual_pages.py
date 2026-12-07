"""Bounded A3 QLI virtual-page candidate reuse for consecutive C1 prefill."""

import json
import os
from collections import Counter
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


def describe_mismatch_row(original_end, candidates, remapped, logical, physical,
                          block_table, used_keys, virtual, baseline):
    """Audit one failing row's page map and the finalized index differences."""
    blocks_per_page = PAGE_ROWS // CANDIDATE_ROWS
    pages_per_source = SOURCE_PAGE_ROWS // PAGE_ROWS
    visible = {block for block in candidates if 0 <= block * CANDIDATE_ROWS < original_end}
    checked_pages = (used_keys + PAGE_ROWS - 1) // PAGE_ROWS
    page_mismatches = 0
    for origin, actual in zip(logical[:checked_pages], physical[:checked_pages]):
        page, offset = divmod(origin, pages_per_source)
        page_mismatches += block_table[page] * pages_per_source + offset != actual
    candidate_mismatches = 0
    for original, mapped in zip(candidates, remapped):
        restored = -1
        if mapped >= 0:
            page, offset = divmod(mapped, blocks_per_page)
            restored = logical[page] * blocks_per_page + offset if page < checked_pages else None
        candidate_mismatches += restored != (original if original in visible else -1)

    old = Counter(index for index in baseline if index >= 0)
    new = Counter(index for index in virtual if index >= 0)
    return {
        "used_keys": used_keys,
        "physical_page_mismatches": page_mismatches,
        "candidate_remap_mismatches": candidate_mismatches,
        "baseline_valid_count": sum(old.values()),
        "virtual_valid_count": sum(new.values()),
        "missing_from_virtual": sum((old - new).values()),
        "extra_in_virtual": sum((new - old).values()),
        "baseline_outside_original_candidates": sum(count for index, count in old.items()
                                                     if index >= original_end or index // CANDIDATE_ROWS not in visible),
        "virtual_outside_original_candidates": sum(count for index, count in new.items()
                                                    if index >= original_end or index // CANDIDATE_ROWS not in visible),
    }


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

    def record_check(self, partition, equal, positions, candidates, table, finalized, reference):
        plan = partition.plan
        if not _RECEIPTS or (equal and (plan.global_end != 262144 or plan.rank != 0)):
            return
        rank = partition.tp_rank
        count = _RANK_RECEIPTS.get(rank, 0)
        if count >= 32 and equal:
            return
        event = {
            "rank": rank, "ratio": plan.ratio, "rows": plan.rows,
            "causal_end": plan.causal_end, "global_end": plan.global_end, "reused": self.last_reused,
            "finalized_equal": equal,
        }
        if not equal:
            try:
                _, _, state, _ = self.cached
                changed = (finalized != reference).any(dim=1).nonzero().flatten().cpu().tolist()
                block_table = table.reshape(-1).cpu().tolist()
                event["changed_rows"] = len(changed)
                event["mismatch_rows"] = []
                for row in changed[:4]:
                    group = row // GROUP_ROWS
                    global_row = plan.start + row
                    position_end = int(positions[global_row].item()) + 1
                    audit = describe_mismatch_row(
                        position_end, candidates[global_row, 0].cpu().tolist(),
                        state.virtual_candidates[row, 0].cpu().tolist(), state.logical[group].cpu().tolist(),
                        state.physical[group].cpu().tolist(), block_table, int(state.used_keys[group].item()),
                        finalized[row].cpu().tolist(), reference[row].cpu().tolist(),
                    )
                    event["mismatch_rows"].append({
                        "partition_row": row, "position_end": position_end,
                        "planned_end": plan.causal_end - plan.rows + row + 1, **audit,
                    })
            except (RuntimeError, TypeError, IndexError, ValueError) as exc:
                event["detail_error"] = type(exc).__name__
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
