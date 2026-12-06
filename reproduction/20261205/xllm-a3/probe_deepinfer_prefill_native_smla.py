#!/usr/bin/env python3
"""Compare explicit-index native sparse MLA with the current A3 prefill path."""

import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import torch


def native_full_rows(query, key, indices, scale, sink, *, singleton_requests=False):
    rows, heads, dimension = query.shape
    page_size = 128
    key_count = key.size(0)
    padding = -key_count % page_size
    if padding:
        key = torch.cat((key, key.new_zeros((padding, 1, dimension))), dim=0)
    pages = key.view(-1, page_size, 1, dimension)
    requests = rows if singleton_requests else 1
    cu_q = (
        torch.arange(rows + 1, dtype=torch.int32, device=query.device) if singleton_requests
        else torch.tensor([0, rows], dtype=torch.int32, device=query.device)
    )
    used_kv = torch.full((requests,), key_count, dtype=torch.int32, device=query.device)
    table = torch.arange(pages.size(0), dtype=torch.int32, device=query.device).repeat(requests, 1)
    width = indices.size(-1)
    native_lengths = torch.full((rows, 1), width, dtype=torch.int32, device=query.device)
    options = dict(
        cmp_ratio=0,
        ori_mask_mode=0,
        cmp_mask_mode=0,
        ori_win_left=0,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        topk_value_mode=1,
    )
    op = torch.ops._C_ascend
    schedule = op.npu_sparse_flash_mla_metadata(
        heads, 1, dimension,
        cu_seqlens_q=cu_q, seqused_ori_kv=used_kv,
        ori_topk_length=native_lengths, batch_size=requests,
        max_seqlen_q=1 if singleton_requests else rows, max_seqlen_ori_kv=key_count,
        ori_topk=indices.size(-1), has_ori_kv=True, has_cmp_kv=False,
        **options,
    )
    result, lse = op.npu_sparse_flash_mla(
        query, ori_kv=pages, ori_sparse_indices=indices, ori_block_table=table,
        cu_seqlens_q=cu_q, seqused_ori_kv=used_kv,
        ori_topk_length=native_lengths, sinks=sink,
        metadata=schedule, softmax_scale=scale,
        return_softmax_lse=True, **options,
    )
    return result, lse.reshape(rows, heads)


def case(rows, heads, topk, keys, variable, device, seed, *, sorted_unique=False):
    gen = torch.Generator().manual_seed(seed)
    q = (torch.randn(rows, heads, 512, generator=gen) * 0.5).to(device, torch.bfloat16)
    k = (torch.randn(keys, 1, 512, generator=gen) * 0.5).to(device, torch.bfloat16)
    if sorted_unique:
        samples = random.Random(seed)
        ids = torch.tensor([
            [list(range(min(128, topk))) + sorted(samples.sample(range(min(128, topk), keys), max(0, topk - 128)))]
            for _ in range(rows)
        ], dtype=torch.int32)
    else:
        ids = torch.randint(keys, (rows, 1, topk), generator=gen, dtype=torch.int32)
    lengths = None
    if variable:
        lengths = torch.randint(1, topk+1, (rows,), generator=gen, dtype=torch.int32)
        if rows > 1:
            lengths[0] = 0
            lengths[-1] = topk
            ids[1, 0, 0] = -1
            ids[1, 0, 1] = keys
        ids = ids.masked_fill(torch.arange(topk)[None, None, :] >= lengths[:, None, None], -1)
        lengths = lengths.to(device)
    return q, k, ids.to(device), 512 ** -0.5, torch.linspace(-1, 1, heads, device=device), lengths


def oracle(query, key, indices, scale, sink, lengths):
    rows, heads, dim = query.shape
    selected = indices.cpu().squeeze(1)
    valid = (selected >= 0) & (selected < key.size(0))
    if lengths is not None:
        valid &= torch.arange(selected.size(1)).unsqueeze(0) < lengths.cpu().unsqueeze(1)
    gathered = key.cpu().squeeze(1).float()[selected.clamp(0, key.size(0)-1).long()]
    scores = torch.einsum("qhd,qkd->qhk", query.cpu().float(), gathered) * scale
    scores.masked_fill_(~valid[:, None], float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    denom = torch.logaddexp(lse, sink.cpu().unsqueeze(0))
    result = torch.einsum("qhk,qkd->qhd", torch.exp(scores - denom.unsqueeze(-1)), gathered)
    return result.reshape(rows, heads, dim), torch.where(valid.any(dim=-1, keepdim=True), lse, float("inf"))


def timing(function, args, repeats):
    data = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start = time.perf_counter()
        function(*args)
        torch.npu.synchronize()
        data.append(round(1000 * (time.perf_counter() - start), 3))
    return data


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--singleton-requests", action="store_true")
    parser.add_argument("--sorted-unique", action="store_true")
    parser.add_argument("--long-keys", action="store_true")
    args = parser.parse_args()
    import torch_npu

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    import vllm_ascend.vllm_ascend_C
    load_module("deepinfer.ascend_910c.ops.mqa_metadata", args.baseline_source / "mqa_metadata.py")
    prefill = load_module("task18_frozen_attention_prefill", args.baseline_source / "attention_prefill.py")

    def triton(query, key, indices, scale, sink, lengths):
        output, _, lse = prefill.flash_mla_sparse_fwd(
            query, key, indices, scale, attn_sink=sink, topk_length=lengths,
        )
        return output, lse

    def native_prefill(query, key, indices, scale, sink, lengths):
        full = ((indices >= 0) & (indices < key.size(0))).all(dim=-1).squeeze(1)
        if lengths is not None:
            full &= lengths >= indices.size(-1)
        counts = full.nonzero().squeeze(-1)
        if counts.numel() == query.size(0):
            return native_full_rows(query, key, indices, scale, sink, singleton_requests=args.singleton_requests)
        if not counts.numel():
            return triton(query, key, indices, scale, sink, lengths)
        fallback = (~full).nonzero().squeeze(-1)
        fast, fast_lse = native_full_rows(
            query.index_select(0, counts), key, indices.index_select(0, counts), scale, sink,
            singleton_requests=args.singleton_requests,
        )
        slow, slow_lse = triton(
            query.index_select(0, fallback), key, indices.index_select(0, fallback), scale, sink,
            None if lengths is None else lengths.index_select(0, fallback),
        )
        output = torch.empty_like(query)
        lse = torch.empty(query.shape[:2], dtype=torch.float32, device=query.device)
        output.index_copy_(0, counts, fast).index_copy_(0, fallback, slow)
        lse.index_copy_(0, counts, fast_lse).index_copy_(0, fallback, slow_lse)
        return output, lse

    cases = []
    for rows, heads, topk, keys, variable in ((1, 64, 128, 257, False),
                                             (7, 64, 640, 1131, False),
                                             (7, 64, 640, 1131, True)):
        values = case(rows, heads, topk, keys, variable, device, rows + topk)
        result, lse = native_prefill(*values)
        expected, expected_lse = oracle(*values)
        old, old_lse = triton(*values)
        finite = expected_lse.isfinite()
        native_diff = (result.cpu().float() - expected).abs().max().item()
        triton_diff = (old.cpu().float() - expected).abs().max().item()
        case_result = {
            "rows": rows, "heads": heads, "topk": topk, "key_rows": keys,
            "variable_lengths_and_invalid_indices": variable,
            "native_max_output_abs_error": native_diff,
            "native_max_output_abs_error_by_row": (
                result.cpu().float() - expected
            ).abs().amax(dim=(1, 2)).tolist(),
            "triton_max_output_abs_error": triton_diff,
            "native_finite_lse_max_abs_error": (lse.cpu()[finite] - expected_lse[finite]).abs().max().item(),
            "triton_finite_lse_max_abs_error": (old_lse.cpu()[finite] - expected_lse[finite]).abs().max().item(),
            "native_empty_row_positive_infinity": bool(torch.isposinf(lse.cpu()[~finite]).all()),
            "lse_matches_reference_at_original_tolerance": torch.allclose(
                lse.cpu()[finite], expected_lse[finite], atol=0.005, rtol=0.003,
            ),
            "bitwise_kernel_outputs_equal": torch.equal(result, old),
        }
        cases.append(case_result)
        print("prefill_case", json.dumps(case_result, separators=(",", ":")), flush=True)
        torch.testing.assert_close(result.cpu().float(), expected, atol=0.002, rtol=0.015)

    result = {"scope": "Same 910C logical device, isolated synthetic prefill shapes, BF16; partial and empty rows use the existing Triton kernel",
              "native_backend": "SparseFlashMla BF16 TND/PA_BBND explicit indices",
              "singleton_requests": args.singleton_requests,
              "sorted_unique_large_rows": args.sorted_unique,
              "correctness": cases}
    if args.timing:
        measurements = []
        for rows, key_rows in ((512, 16384), (2048, 65536 if args.long_keys else 16384)):
            values = case(rows, 64, 640, key_rows, False, device, 41, sorted_unique=args.sorted_unique)
            new, _ = native_prefill(*values)
            reference, _ = triton(*values)
            error_by_row = (new.float() - reference.float()).abs().flatten(1).amax(dim=-1)
            worst = error_by_row.cpu().topk(6).indices.to(device)
            q, key, indices, scale, sink, lengths = values
            expected, _ = oracle(q.index_select(0, worst), key, indices.index_select(0, worst), scale, sink, lengths)
            print("large_row_oracle", json.dumps({
                "rows": rows,
                "native_max_abs_error": (new.index_select(0, worst).cpu().float() - expected).abs().max().item(),
                "triton_max_abs_error": (reference.index_select(0, worst).cpu().float() - expected).abs().max().item(),
            }), flush=True)
            torch.testing.assert_close(new, reference, atol=0.002, rtol=0.015)
            for _ in range(3):
                repeated, _ = native_prefill(*values)
                torch.testing.assert_close(repeated, new, atol=0, rtol=0)
            measurements.append({
                "rows": rows, "heads": 64, "key_rows": key_rows, "topk": 640,
                "native": timing(native_prefill, values, 3),
                "current": timing(triton, values, 3),
            })
        result["diagnostic_timings_ms_including_python_dispatch"] = measurements
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
