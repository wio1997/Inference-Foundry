"""Compare the stock CSA2 score, stable picks and pool with an A3 fused score."""

import argparse
import ast
import json
from pathlib import Path
import statistics

import torch
import torch_npu

from xllm_csa2_fused_indexer import (
    fused_indexer_prefix_limits,
    fused_indexer_score,
    fused_indexer_score_prefix,
)


def load_reference(path):
    names = {"_indexer_score", "_indexer_prefill_tile_rows", "_select_candidate_blocks"}
    constants = {"_INDEXER_QUERY_TILE", "_INDEXER_SCORE_TILE_ELEMENTS"}
    nodes = [node for node in ast.parse(path.read_bytes()).body
             if (isinstance(node, ast.FunctionDef) and node.name in names)
             or (isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets))]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def measure(run):
    values = []
    peak = 0
    for _ in range(3):
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = run()
        end.record()
        torch.npu.synchronize()
        values.append(start.elapsed_time(end))
        peak = max(peak, torch.npu.max_memory_allocated() - before)
        del output
    return {"median_ms": statistics.median(values), "sample_ms": values, "extra_peak_bytes": peak}


def candidate_fixture(rows, capacity, grouped):
    device = "npu:0"

    def values(shape):
        if not grouped:
            return torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.2)
        # Binary scales on discrete values exercise quantized inputs after dequantization.
        codes = torch.randint(-6, 7, (*shape[:-1], 4, 32), device=device).to(torch.float32)
        power = torch.randint(-4, -1, (*shape[:-1], 4, 1), device=device).to(torch.float32)
        return (codes * torch.exp2(power)).reshape(shape).to(torch.bfloat16)

    query = values((rows, 32, 128))
    keys = values((capacity, 128))
    weights = torch.randn((rows, 32), device=device, dtype=torch.bfloat16).mul_(0.2)
    query[1].zero_()
    visible = torch.arange(capacity - rows + 1, capacity + 1, device=device)
    visible[0] = 0
    visible[1] = 517
    return query, keys, weights, visible


def check_case(reference, rows, capacity, grouped, query_blocks, group_rows, causal_prefix):
    query, keys, weights, visible = candidate_fixture(rows, capacity, grouped)
    columns = torch.arange(capacity, device=query.device)
    tile_rows = reference["_indexer_prefill_tile_rows"](query.size(1), capacity)

    def run(score_fn, rows_per_call, *, prefix_query_tile=None):
        token_picks = []
        block_picks = []
        limits = None if prefix_query_tile is None else fused_indexer_prefix_limits(visible, rows_per_call)
        for start in range(0, rows, rows_per_call):
            tile = slice(start, start + rows_per_call)
            if limits is None:
                scores = score_fn(query[tile], keys, weights[tile])
            else:
                scores = fused_indexer_score_prefix(
                    query[tile], keys, weights[tile], limits[start // rows_per_call], query_tile=prefix_query_tile
                )
            scores.masked_fill_(columns >= visible[tile, None], float("-inf"))
            blocks = reference["_select_candidate_blocks"](scores, visible[tile], 2048, 8, packed=True)
            picks = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :512]
            picks = picks.sort(dim=-1).values
            token_picks.append(torch.where(torch.isfinite(scores.gather(-1, picks)), picks, -1))
            block_picks.append(blocks)
        return torch.cat(token_picks), torch.cat(block_picks)

    baseline_score = lambda q, k, w: reference["_indexer_score"](q, k, w, reuse_score=True)
    baseline = run(baseline_score, tile_rows)
    baseline_stats = measure(lambda: run(baseline_score, tile_rows))
    variants = []
    for query_tile in query_blocks:
        fused = lambda q, k, w: fused_indexer_score(q, k, w, query_tile=query_tile)
        for rows_per_call in group_rows or (tile_rows,):
            prefix_query_tile = query_tile if causal_prefix else None
            after = run(fused, rows_per_call, prefix_query_tile=prefix_query_tile)
            trial = {"query_tile": query_tile, "fused_rows_per_call": rows_per_call}
            for name, control, result in zip(("tokens", "blocks"), baseline, after):
                trial[f"exact_{name}"] = bool(torch.equal(control, result))
                trial[f"different_{name}_rows"] = (control != result).any(dim=-1).sum().item()
            blocks = baseline[1].sort(dim=-1).values
            fused_blocks = after[1].sort(dim=-1).values
            trial["different_block_set_rows"] = (blocks != fused_blocks).any(dim=-1).sum().item()
            left = baseline_score(query[:tile_rows], keys, weights[:tile_rows])
            right = fused(query[:tile_rows], keys, weights[:tile_rows])
            trial["max_abs_score_error"] = (left - right).abs().max().item()
            trial["scores_finite"] = bool(torch.isfinite(right).all().item())
            del left, right, after, blocks, fused_blocks
            trial.update(measure(lambda: run(fused, rows_per_call, prefix_query_tile=prefix_query_tile)))
            variants.append(trial)
    print(json.dumps({"rows": rows, "compressed_keys": capacity, "grouped_binary_fixture": grouped,
                      "actual_query_tile": tile_rows, "stock": baseline_stats, "causal_prefix": causal_prefix,
                      "fused_variants": variants}), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--query-tiles", type=int, choices=(1, 2, 4), nargs="+", default=(2, 4))
    parser.add_argument("--fused-tile-rows", type=int, choices=(128, 256), nargs="+")
    parser.add_argument("--long-chunk", action="store_true")
    parser.add_argument("--causal-prefix", action="store_true")
    parser.add_argument("--only-full-chunks", action="store_true")
    args = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(63829)
    reference = load_reference(args.reference)
    cases = [(257, 8192, True), (512, 32768, True), (65, 16384, False)]
    if args.only_full_chunks:
        cases = [(8192, 8192, True), (8192, 16384, True), (8192, 24576, True)]
    if args.long_chunk:
        cases.append((8192, 32768, True))
    for values in cases:
        check_case(reference, *values, args.query_tiles, args.fused_tile_rows, args.causal_prefix)


if __name__ == "__main__":
    main()
