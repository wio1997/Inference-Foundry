"""Observe the block coverage of the existing SGLang A3 QLI candidate producer."""

import json
import os
from pathlib import Path


OBSERVATION_DIR = os.environ.get("SGLANG_QLI_WORK_CAPTURE_DIR")
TARGET_END = 262144
KEYS_PER_CANDIDATE = 8
QUERIES_PER_TILE = 4
KEYS_PER_TILE = 2048
TOPK = 512
_CAPTURED_RANKS = set()


def candidate_geometry(candidate_rows, first_causal_end, compression_ratio):
    """Summarize eligible work for each query and each four-query cube tile."""
    if not candidate_rows or first_causal_end < 1 or compression_ratio not in (1, 2):
        raise ValueError("Expected consecutive queries with an exclusive causal end")
    dense_queries_keys = 0
    candidate_queries_keys = 0
    full_tile_count = 0
    occupied_tile_count = 0
    structural_fallback_rows = 0
    grouped_tiles = set()
    candidates_per_tile = KEYS_PER_TILE // KEYS_PER_CANDIDATE
    for index, row in enumerate(candidate_rows):
        end = (first_causal_end + index) // compression_ratio
        valid_position_blocks = (end + KEYS_PER_CANDIDATE - 1) // KEYS_PER_CANDIDATE
        blocks = {block for block in row if 0 <= block < valid_position_blocks}
        covered = sum(min(KEYS_PER_CANDIDATE, end - block * KEYS_PER_CANDIDATE) for block in blocks)
        dense_queries_keys += end
        candidate_queries_keys += covered
        structural_fallback_rows += covered < min(TOPK, end)
        grouped_tiles.update(block // candidates_per_tile for block in blocks)
        if (index + 1) % QUERIES_PER_TILE == 0 or index + 1 == len(candidate_rows):
            full_tile_count += (end + KEYS_PER_TILE - 1) // KEYS_PER_TILE
            occupied_tile_count += len(grouped_tiles)
            grouped_tiles.clear()
    return {
        "rows": len(candidate_rows),
        "first_causal_end": first_causal_end,
        "compression_ratio": compression_ratio,
        "dense_query_key_pairs": dense_queries_keys,
        "candidate_query_key_pairs": candidate_queries_keys,
        "full_query_key_tiles": full_tile_count,
        "candidate_occupied_query_key_tiles": occupied_tile_count,
        "structural_fallback_rows": structural_fallback_rows,
    }


def observe_producer(partition, published):
    """Capture only the first selected final chunk on each attention-TP leader."""
    plan = partition.plan
    rank = partition.tp_rank
    if (
        not OBSERVATION_DIR or plan.global_end != TARGET_END or plan.rank != 0
        or rank in _CAPTURED_RANKS
    ):
        return
    if plan.ratio != 2 or tuple(published.shape) != (plan.rows, 1, 2048):
        raise ValueError("Expected the sampled A3 candidate producer geometry")
    summary = candidate_geometry(published.detach().cpu().squeeze(1).tolist(),
                                 plan.causal_end - plan.rows + 1, plan.ratio)
    summary["rank"] = rank
    summary["global_end"] = plan.global_end
    summary["scope"] = "Candidate eligibility. Device-to-host diagnostic without calibrated timing."
    out = Path(OBSERVATION_DIR) / f"rank{rank}-end{plan.global_end}.json"
    with out.open("x") as receipt:
        json.dump(summary, receipt, indent=2)
        receipt.write("\n")
    _CAPTURED_RANKS.add(rank)
