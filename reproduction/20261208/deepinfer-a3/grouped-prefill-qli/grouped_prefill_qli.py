"""Prepare contiguous, page-equivalent query groups for DeepInfer A3 Prefill."""

import json
import os
from pathlib import Path
import time

import torch


MODE = os.environ.get("DEEPINFER_TASK18_QLI_GROUPING", "off")
MAX_GROUP_ROWS = 2048
SHADOW_BUCKETS = (8192, 32768, 65536, 114688)
BENCHMARK_PHASES = Path("/run-task/aisbench/phase_boundaries.jsonl")
shadowed_buckets = set()
formal_started = False


def make_plan(tables, lengths, positions, offsets, page_size, ratio, max_k):
    """Return groups in the existing query order, or fall back for invalid metadata."""
    rows, pages = tables.shape
    if not (positions.shape == lengths.shape == offsets.shape == (rows,)) or rows <= 1:
        return None
    pages = min(pages, (max_k + page_size - 1) // page_size)
    page_start = torch.arange(pages, device=tables.device, dtype=torch.int32) * page_size
    # Visibility is nondecreasing inside a group. Comparing adjacent rows over
    # the earlier row's visible pages proves equivalence to the last row's table.
    visible = page_start < lengths[:-1, None]
    changed = ((tables[:-1, :pages] != tables[1:, :pages]) & visible).any(dim=1)
    edge = ((positions[1:] != positions[:-1] + 1) | (offsets[1:] != offsets[:-1])
            | (positions[1:] < 0) | (positions[:-1] < 0) | changed)
    breaks = torch.cat((torch.ones_like(edge[:1]), edge))
    summary = torch.stack((positions, lengths, breaks), dim=1).cpu().tolist()

    runs = []
    first = 0
    for row, (pos, length, boundary) in enumerate(summary):
        if length < 0 or length > min(max_k, pages * page_size) or length != max(0, (pos + 1) // ratio):
            return None
        if row > first and (boundary or row - first == MAX_GROUP_ROWS):
            runs.append((first, row))
            first = row
    runs.append((first, rows))
    if len(runs) == rows:
        return None

    starts = [left for left, _ in runs]
    ends = [right - 1 for _, right in runs]
    prefix_ends = [max(0, summary[end][0] + 1) for end in ends]
    return starts, ends, prefix_ends, max(right - left for left, right in runs)


def grouped_operations(key, tables, lengths, positions, offsets, metadata_cache, *,
                       heads, dim, topk, ratio, max_k):
    """Cache geometry once per metadata view, including distinct YoCo views."""
    if MODE == "off" or offsets is None or ratio != 2:
        return None
    tensors = (tables, lengths, positions, offsets)
    cache_key = ("qli.grouped_mode3", ratio, heads, dim, topk, max_k, *(t.data_ptr() for t in tensors))
    if cache_key in metadata_cache:
        previous, operations = metadata_cache[cache_key]
        if all(old is new for old, new in zip(previous, tensors, strict=True)):
            return operations

    plan = make_plan(tables, lengths, positions, offsets, key.shape[1], ratio, max_k)
    if plan is None:
        metadata_cache[cache_key] = (tensors, None)
        return None

    starts, ends, prefix_ends, width = plan
    device = tables.device
    cu_q = torch.tensor([*starts, tables.shape[0]], dtype=torch.int32, device=device)
    compressed = torch.tensor([end // ratio for end in prefix_ends], dtype=torch.int32, device=device)
    residual = torch.tensor([end % ratio for end in prefix_ends], dtype=torch.int32, device=device)
    table = tables.index_select(0, torch.tensor(ends, dtype=torch.int64, device=device))
    geometry = dict(cu_seqlens_q=cu_q, seqused_k=compressed, cmp_residual_k=residual,
                    max_seqlen_q=width, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=ratio)
    meta = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        heads, 1, dim, topk, 2, batch_size=len(ends), max_seqlen_k=max_k, **geometry,
    )
    operations = (table, meta, geometry, max(prefix_ends) // ratio, len(ends))
    metadata_cache[cache_key] = (tensors, operations)
    return operations


def grouped_score(q, key, weights, q_scale, k_scale, topk, candidate_blocks, candidate_block_size, operations):
    table, meta, geometry, _, _ = operations
    selected, _, candidate_out = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        q, key, weights.to(torch.float16), q_scale, k_scale, topk, 2,
        block_table=table, metadata=meta, candidate_mode=3,
        candidate_topk_blocks=candidate_blocks, candidate_block_size=candidate_block_size, **geometry,
    )
    return selected, candidate_out


def shadow_bucket(operations):
    global formal_started
    if MODE not in ("shadow", "qualify") or formal_started:
        return None
    _, _, _, longest, _ = operations
    if longest < SHADOW_BUCKETS[0]:
        return None
    bucket = sum(longest >= boundary for boundary in SHADOW_BUCKETS)
    if bucket in shadowed_buckets:
        return None
    phase = benchmark_phase(BENCHMARK_PHASES)
    if MODE == "qualify" and phase == "formal":
        formal_started = True
    if phase is None or formal_started:
        return None
    shadowed_buckets.add(bucket)
    return bucket, phase


def benchmark_phase(boundaries):
    """Return a started AISBench phase, excluding service initialization and smoke."""
    try:
        lines = boundaries.read_text().splitlines(keepends=True)
    except FileNotFoundError:
        return None
    phase = None
    for line in lines:
        if line.endswith("\n"):
            entry = json.loads(line)
            if entry["stage"] == "before_CLI":
                phase = entry["phase"]
    return phase


def check_shadow(sample, operations, grouped, baseline):
    from deepinfer.utils import allow_cuda_sync

    bucket, phase = sample
    _, _, geometry, longest, groups = operations
    mismatch = (grouped != baseline).any()
    with allow_cuda_sync():
        equivalent = not mismatch.cpu().item()
    distributed = torch.distributed
    print(json.dumps({
        "event": "deepinfer-grouped-prefill-qli-shadow",
        "rank": distributed.get_rank() if distributed.is_initialized() else int(os.environ.get("RANK", -1)),
        "bucket": bucket,
        "benchmark_phase": phase,
        "wall_epoch_seconds": time.time(),
        "query_rows": grouped.shape[0],
        "groups": groups,
        "max_query_group_width": geometry["max_seqlen_q"],
        "max_compressed_prefix": longest,
        "raw_indices_equal": equivalent,
    }), flush=True)
    if not equivalent:
        raise RuntimeError("Grouped DeepInfer QLI output differs from the original singleton path")
