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
    fallback_adjusted_tile_count = 0
    dense_group_keys = 0
    compact_group_keys = 0
    structural_fallback_rows = 0
    group_fallback = False
    grouped_blocks = set()
    candidates_per_tile = KEYS_PER_TILE // KEYS_PER_CANDIDATE
    for index, row in enumerate(candidate_rows):
        end = (first_causal_end + index) // compression_ratio
        valid_position_blocks = (end + KEYS_PER_CANDIDATE - 1) // KEYS_PER_CANDIDATE
        blocks = {block for block in row if 0 <= block < valid_position_blocks}
        covered = sum(min(KEYS_PER_CANDIDATE, end - block * KEYS_PER_CANDIDATE) for block in blocks)
        dense_queries_keys += end
        candidate_queries_keys += covered
        needs_fallback = covered < min(TOPK, end)
        structural_fallback_rows += needs_fallback
        group_fallback |= needs_fallback
        grouped_blocks.update(blocks)
        if (index + 1) % QUERIES_PER_TILE == 0 or index + 1 == len(candidate_rows):
            tiles = (end + KEYS_PER_TILE - 1) // KEYS_PER_TILE
            occupied = len({block // candidates_per_tile for block in grouped_blocks})
            full_tile_count += tiles
            occupied_tile_count += occupied
            dense_group_keys += end
            if group_fallback:
                # A group containing an undersized candidate row must retain
                # the existing dense fallback if it can influence TopK.
                fallback_adjusted_tile_count += tiles
                compact_group_keys += end
            else:
                fallback_adjusted_tile_count += occupied
                compact_group_keys += sum(
                    min(KEYS_PER_CANDIDATE, end - block * KEYS_PER_CANDIDATE) for block in grouped_blocks
                )
            grouped_blocks.clear()
            group_fallback = False
    return {
        "rows": len(candidate_rows),
        "first_causal_end": first_causal_end,
        "compression_ratio": compression_ratio,
        "dense_query_key_pairs": dense_queries_keys,
        "candidate_query_key_pairs": candidate_queries_keys,
        "full_query_key_tiles": full_tile_count,
        "candidate_occupied_query_key_tiles": occupied_tile_count,
        "candidate_tiles_with_dense_fallback": fallback_adjusted_tile_count,
        "dense_group_key_rows": dense_group_keys,
        "compacted_group_key_rows_with_dense_fallback": compact_group_keys,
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
    shape = tuple(published.shape)
    row_shape = shape if len(shape) == 2 else (shape[0], shape[2]) if len(shape) == 3 and shape[1] == 1 else ()
    dtype = str(published.dtype)
    if (
        plan.ratio not in (1, 2) or not row_shape or row_shape[0] != plan.rows
        or not 0 < row_shape[1] <= 2048 or dtype not in ("torch.int32", "torch.int64")
    ):
        out = Path(OBSERVATION_DIR) / f"rank{rank}-unsupported-shape.json"
        try:
            with out.open("x") as receipt:
                json.dump({"rank": rank, "shape": shape, "dtype": dtype, "ratio": plan.ratio}, receipt)
        except FileExistsError:
            pass
        return
    matrix = published.detach().cpu().reshape(row_shape)
    summary = candidate_geometry(matrix.tolist(), plan.causal_end - plan.rows + 1, plan.ratio)
    summary["observed_candidate_shape"] = shape
    summary["observed_candidate_dtype"] = dtype
    summary["rank"] = rank
    summary["global_end"] = plan.global_end
    summary["scope"] = "Candidate eligibility. Device-to-host diagnostic without calibrated timing."
    out = Path(OBSERVATION_DIR) / f"rank{rank}-end{plan.global_end}.json"
    with out.open("x") as receipt:
        json.dump(summary, receipt, indent=2)
        receipt.write("\n")
    _CAPTURED_RANKS.add(rank)
