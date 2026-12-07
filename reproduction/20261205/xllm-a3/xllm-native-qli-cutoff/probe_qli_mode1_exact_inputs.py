"""Compare the native A3 QLI producer and the xLLM reference on exact INT8 values."""

import argparse
import ast
import json
from pathlib import Path
import statistics

import torch
import torch_npu

from a3_donor_bindings_g4 import make_bindings
from sglang.srt.hardware_backend.npu.utils import init_npu_backend


def reference_methods(path):
    tree = ast.parse(path.read_bytes())
    methods = {"_indexer_score", "_select_candidate_blocks"}
    chosen = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"), scope)
    return scope


def device_measure(run):
    elapsed = []
    for _ in range(3):
        torch.npu.synchronize()
        a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
        a.record()
        value = run()
        b.record()
        torch.npu.synchronize()
        elapsed.append(a.elapsed_time(b))
        del value
    return {"median_ms": statistics.median(elapsed), "samples_ms": elapsed}


def canonical(tensor):
    return tensor.reshape(tensor.size(0), -1).sort(dim=-1).values


def omitted_rows(expected, offered):
    ordered = canonical(offered)
    positions = torch.searchsorted(ordered, expected.contiguous())
    collected = ordered.gather(-1, positions.clamp(max=ordered.size(1) - 1))
    misses = (expected >= 0) & ((positions == ordered.size(1)) | (collected != expected))
    return int(misses.any(dim=-1).sum().item())


def cutoff_audit(score, expected, picked):
    target = score.gather(-1, expected.clamp(min=0).long()).masked_fill_(expected < 0, float("inf"))
    found = score.gather(-1, picked.clamp(min=0).long())
    cutoff = target.amin(dim=-1, keepdim=True)
    eligible = (picked >= 0) & torch.isfinite(cutoff)
    deficit = (cutoff - found).masked_fill_(~eligible, 0)
    finite_deficit = torch.where(torch.isfinite(deficit), deficit, 0.0)
    return int((deficit > 0).any(dim=-1).sum().item()), max(0.0, finite_deficit.max().item())


def compare(ops, ref, rows, capacity, audit_coverage, rerank_tokens, fused_rerank, split_rerank):
    device = "npu:0"
    page, heads, width, topk, count = 128, 32, 128, 512, 2048
    pages = capacity // page
    generator = torch.Generator().manual_seed(341731 + capacity)
    q = torch.randint(-32, 32, (rows, heads, width), dtype=torch.int8, generator=generator).to(device)
    k = torch.randint(-32, 32, (pages, page, 1, width), dtype=torch.int8, generator=generator).to(device)
    weights = torch.randn((rows, heads), device=device, dtype=torch.float16).mul_(0.04)
    q_scale = torch.full((rows, heads), 2.0 ** -5, dtype=torch.float16, device=device)
    k_scale = torch.full((pages, page, 1), 2.0 ** -4, dtype=torch.float16, device=device)
    table = torch.randperm(pages, generator=generator).to(device=device, dtype=torch.int32).reshape(1, pages)
    cu_q = torch.tensor([0, rows], device=device, dtype=torch.int32)
    used = torch.tensor([capacity], device=device, dtype=torch.int32)
    visible = torch.arange(capacity - rows + 1, capacity + 1, device=device)
    columns = torch.arange(capacity, device=device)
    k_logical = k.index_select(0, table.flatten().long()).reshape(capacity, width).bfloat16() * (2.0 ** -4)
    q_bf16 = q.bfloat16() * (2.0 ** -5)
    def metadata(picks):
        return ops.qli_metadata(heads, 1, width, picks, 2, cu_seqlens_q=cu_q, seqused_k=used,
                                batch_size=1, max_seqlen_q=rows, max_seqlen_k=capacity,
                                layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1)

    meta = metadata(topk)

    def call(picks, blocks, plan, mode=1):
        return ops.qli(q, k, weights, q_scale, k_scale, picks, 2,
                       block_table=table, metadata=plan, candidate_topk_index=None,
                       candidate_mode=mode, candidate_topk_blocks=blocks, candidate_block_size=8,
                       cu_seqlens_q=cu_q, seqused_k=used, max_seqlen_q=rows,
                       layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1)

    def native():
        return call(topk, count, meta)

    audit = {}

    def stock(observed=None, produce_blocks=True):
        tokens, candidates = [], []
        chunk = min(256, (1 << 25) // (heads * capacity))
        for offset in range(0, rows, chunk):
            sl = slice(offset, offset + chunk)
            score = ref["_indexer_score"](q_bf16[sl], k_logical, weights[sl], reuse_score=True)
            score.masked_fill_(columns >= visible[sl, None], float("-inf"))
            picks = torch.argsort(score, descending=True, stable=True)[..., :topk]
            selected = torch.where(torch.isfinite(score.gather(-1, picks)), picks, -1).to(torch.int32)
            tokens.append(selected)
            if not produce_blocks:
                continue
            blocks = ref["_select_candidate_blocks"](score, visible[sl], count, 8, packed=True)
            if blocks.size(-1) < count:
                blocks = torch.nn.functional.pad(blocks, (0, count - blocks.size(-1)), value=-1)
            candidates.append(blocks)
            if observed is not None:
                worse, gap = cutoff_audit(score, selected, observed[0][sl])
                audit["native_token_below_reference_cutoff_rows"] += worse
                audit["worst_token_score_deficit"] = max(audit["worst_token_score_deficit"], gap)
                block_scores = score.unflatten(-1, (-1, 8)).amax(dim=-1)
                last_block = (visible[sl] - 1) // 8
                newest = torch.arange(block_scores.size(1), device=device) == last_block[:, None]
                block_scores.masked_fill_(newest, float("inf"))
                worse, gap = cutoff_audit(block_scores, blocks, observed[1][sl])
                audit["native_block_below_reference_cutoff_rows"] += worse
                audit["worst_block_score_deficit"] = max(audit["worst_block_score_deficit"], gap)
                audit["rows_missing_newest_block"] += int((observed[1][sl] != last_block[:, None]).all(-1).sum().item())
        return torch.cat(tokens), torch.cat(candidates) if produce_blocks else None

    actual, scores, native_blocks = native()
    if audit_coverage:
        audit.update(native_token_below_reference_cutoff_rows=0, worst_token_score_deficit=0.0,
                     native_block_below_reference_cutoff_rows=0, worst_block_score_deficit=0.0,
                     rows_missing_newest_block=0)
    observed = (actual.reshape(rows, topk), native_blocks.reshape(rows, count)) if audit_coverage else None
    expected, stock_blocks = stock(observed)
    assert actual.numel() == expected.numel() and native_blocks.numel() == stock_blocks.numel()
    token_diff = (canonical(actual) != canonical(expected)).any(dim=-1)
    block_diff = (canonical(native_blocks) != canonical(stock_blocks)).any(dim=-1)
    logical = actual.reshape(rows, topk)
    invalid = ((logical >= visible[:, None]) | (logical < -1)).sum()
    valid = (logical >= 0).sum(dim=-1)
    if audit_coverage:
        expanded_tokens, expanded_blocks = 1024, count
        try:
            larger_meta = metadata(expanded_tokens)
            wide = lambda: call(expanded_tokens, expanded_blocks, larger_meta)
            offered, _, offered_blocks = wide()
            audit.update(oversampled_tokens=expanded_tokens, oversampled_blocks=expanded_blocks,
                         token_set_omitted_rows=omitted_rows(expected, offered),
                         candidate_block_set_omitted_rows=omitted_rows(stock_blocks, offered_blocks),
                         oversampled_native=device_measure(wide))
        except RuntimeError as error:
            audit["oversampling_runtime_error"] = str(error).splitlines()[0][:240]
    replay = {}
    if rerank_tokens:
        wide_topk = 1024
        wide_meta = metadata(wide_topk)

        def native_candidates():
            return call(wide_topk, count, wide_meta, mode=3)[0]

        def rerank(chunk, fused=False):
            index = canonical(native_candidates())
            picked = []
            for start in range(0, rows, chunk):
                sl = slice(start, start + chunk)
                candidates = index[sl]
                if fused:
                    from xllm_indexer_shortlist_rescore import rescore

                    score = rescore(q_bf16[sl], k_logical, weights[sl], candidates, split=split_rerank)
                else:
                    found = candidates >= 0
                    selected = k_logical.index_select(0, candidates.clamp_min(0).long().flatten())
                    selected = selected.reshape(*candidates.shape, width)
                    score = torch.bmm(q_bf16[sl].float(), selected.float().transpose(1, 2)).relu_()
                    score.mul_(weights[sl].float().unsqueeze(-1))
                    score = score.sum(dim=1).masked_fill_(~found, float("-inf"))
                positions = torch.argsort(score, descending=True, stable=True)[..., :topk]
                result = candidates.gather(-1, positions)
                picked.append(torch.where(torch.isfinite(score.gather(-1, positions)), result, -1))
            return torch.cat(picked)

        replay["mode3_native_coverage_omitted_rows"] = omitted_rows(expected, native_candidates())
        replay["stock_tokens_only"] = device_measure(lambda: stock(produce_blocks=False))
        replay["variants"] = []
        for chunk in ((128, 256) if fused_rerank else (16, 64)):
            picked = rerank(chunk, fused_rerank)
            missing = (canonical(picked) != canonical(expected)).any(dim=-1).sum().item()
            replay["variants"].append({"query_rows_per_tile": chunk, "token_set_different_rows": int(missing),
                                       "fused": fused_rerank, "separate_head_reduction": split_rerank,
                                       **device_measure(lambda: rerank(chunk, fused_rerank))})
    return {
        "queries": rows, "key_capacity": capacity,
        "token_set_different_rows": int(token_diff.sum().item()),
        "candidate_block_set_different_rows": int(block_diff.sum().item()),
        "native_causal_violation_count": int(invalid.item()),
        "invalid_valid_count_rows": int((valid != visible.clamp(max=topk)).sum().item()),
        "native_scores_returned": scores is not None and scores.numel() > 0,
        "native": device_measure(native), "stock": device_measure(stock),
        "cutoff_and_coverage": audit,
        "token_only_rerank": replay,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--audit-coverage", action="store_true")
    parser.add_argument("--re-rank", action="store_true")
    parser.add_argument("--fused-rerank", action="store_true")
    parser.add_argument("--split-rerank", action="store_true")
    args = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    init_npu_backend()
    torch.npu.manual_seed(341731)
    ops = make_bindings()
    methods = reference_methods(args.reference)
    cases = ((8192, 32768),) if args.re_rank else ((512, 8192), (8192, 32768))
    for rows, capacity in cases:
        result = compare(ops, methods, rows, capacity, args.audit_coverage, args.re_rank,
                         args.fused_rerank, args.split_rerank)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
