"""Compare the two actual SparseFlashMla geometries for the same causal rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu


ROWS = 8192
HEADS = 16
HEAD_DIM = 512
TP_SIZE = 4
LOCAL_ROWS = ROWS // TP_SIZE
PAGE = 128
TOPK = 512
ENDPOINTS = (8192, 32768, 65536, 131072, 262144)


def make_data(end, ratio, generator):
    pages = (end + PAGE - 1) // PAGE
    ori = torch.randn((pages, PAGE, 1, HEAD_DIM), dtype=torch.bfloat16, generator=generator).npu()
    cmp = torch.randn((pages, PAGE // ratio, 1, HEAD_DIM), dtype=torch.bfloat16, generator=generator).npu()
    table = torch.arange(pages, dtype=torch.int32, device="npu").view(1, -1)
    usable = (torch.arange(end - ROWS + 1, end + 1, dtype=torch.int32, device="npu") // ratio).unsqueeze(1)
    slot = torch.arange(TOPK, dtype=torch.int32, device="npu").unsqueeze(0)
    sampled = slot * usable // TOPK
    indices = torch.where(usable >= TOPK, sampled, torch.where(slot < usable, slot, -1))
    return {"ori_kv": ori, "cmp_kv": cmp, "ori_block_table": table, "cmp_block_table": table,
            "cmp_sparse_indices": indices.unsqueeze(1).contiguous()}


def prepare(ops, data, sink, rows, heads, end, ratio):
    cu = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    ori = torch.tensor([end], dtype=torch.int32, device="npu")
    comp = torch.tensor([end // ratio], dtype=torch.int32, device="npu")
    residual = torch.tensor([end % ratio], dtype=torch.int32, device="npu") if ratio == 2 else None
    common = dict(cu_seqlens_q=cu, seqused_ori_kv=ori, seqused_cmp_kv=comp,
                  cmp_residual_kv=residual, cmp_ratio=ratio, ori_mask_mode=4, cmp_mask_mode=3,
                  ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND")

    def make_metadata(lengths=None):
        descriptor = common if lengths is None else {**common, **lengths}
        return ops.sparse_metadata(heads, 1, HEAD_DIM, **descriptor, batch_size=1, max_seqlen_q=rows,
                                   max_seqlen_ori_kv=end, max_seqlen_cmp_kv=end // ratio,
                                   ori_topk=0, ori_topk_length=None, cmp_topk=TOPK,
                                   has_ori_kv=True, has_cmp_kv=True)

    metadata = make_metadata()
    assert metadata.shape == (1024,)
    args = {**data, **common, "metadata": metadata, "sinks": sink,
            "ori_sparse_indices": None, "ori_topk_length": None,
            "softmax_scale": HEAD_DIM ** -0.5, "topk_value_mode": 1, "return_softmax_lse": False}
    return args, make_metadata


def timed(function, count):
    pairs = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(count)]
    for begin, end in pairs:
        begin.record()
        function()
        end.record()
    pairs[-1][1].synchronize()
    return [begin.elapsed_time(end) for begin, end in pairs]


def compare_plans(ops, query, call, make_metadata):
    retained = call["metadata"]
    fresh = make_metadata()
    changed = (retained != fresh).nonzero().flatten().cpu().tolist()
    before = retained.clone()
    output, _ = ops.sparse(query, **call)
    regenerated, _ = ops.sparse(query, **{**call, "metadata": fresh})
    replaced = {}
    for key in ("cu_seqlens_q", "seqused_ori_kv", "seqused_cmp_kv", "cmp_residual_kv"):
        value = call[key]
        replaced[key] = None if value is None else value.clone()
    next_query = -query
    next_call = {**call, **replaced}
    cached_next, _ = ops.sparse(next_query, **next_call)
    fresh_next, _ = ops.sparse(next_query, **{**next_call, "metadata": make_metadata(replaced)})
    return output, {
        "changed_metadata_words": len(changed),
        "first_changed_word": min(changed, default=None),
        "last_changed_word": max(changed, default=None),
        "retained_plan_unchanged_after_use": torch.equal(retained, before),
        "output_bitwise_equal_to_fresh_plan": torch.equal(output, regenerated),
        "next_query_and_length_buffers_match_fresh_plan": torch.equal(cached_next, fresh_next),
    }


def test_case(ops, full_query, local_query, full_sink, end, ratio):
    generator = torch.Generator().manual_seed(end + ratio)
    data = make_data(end, ratio, generator)
    small_call, build_full = prepare(ops, data, full_sink[:HEADS].contiguous(), ROWS, HEADS, end, ratio)
    expected, direct_plan = compare_plans(ops, local_query, small_call, build_full)
    comparisons, shard_calls, build_shard = [], [], []
    for offset in range(0, ROWS, LOCAL_ROWS):
        local_end = end - ROWS + offset + LOCAL_ROWS
        shard_query = full_query.narrow(0, offset, LOCAL_ROWS)
        local = {**data, "cmp_sparse_indices": data["cmp_sparse_indices"][offset:offset + LOCAL_ROWS].contiguous()}
        call, builder = prepare(ops, local, full_sink, LOCAL_ROWS, HEADS * TP_SIZE, local_end, ratio)
        result, plan = compare_plans(ops, shard_query, call, builder)
        selected = result[:, :HEADS]
        reference = expected[offset:offset + LOCAL_ROWS]
        equal = torch.equal(selected, reference)
        delta = 0.0 if equal else (selected.float() - reference.float()).abs().max().item()
        comparisons.append({"local_end": local_end, "bitwise_equal": equal, "max_abs_error": delta,
                            "metadata_comparison": plan})
        shard_calls.append((shard_query, call))
        build_shard.append(builder)
        del result, selected
    del expected
    direct = lambda: ops.sparse(local_query, **small_call)
    # Alternate the direct arm with each shard so the same warmed process
    # observes both layouts, including the longest local prefix.
    direct_ms, shard_ms = [], []
    for query, call in shard_calls:
        handle = lambda: ops.sparse(query, **call)
        timed(direct, 3)
        timed(handle, 3)
        direct_ms.extend(timed(direct, 8))
        shard_ms.append(timed(handle, 12))
        direct_ms.extend(timed(direct, 4))
    return {"end": end, "ratio": ratio, "direct_kernel_ms": direct_ms, "shard_kernel_ms": shard_ms,
            "direct_metadata_ms": timed(build_full, 8),
            "sharded_metadata_ms": [timed(builder, 4) for builder in build_shard],
            "direct_metadata_comparison": direct_plan, "layout_checks": comparisons}


def probe(extension, endpoint):
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.init()
    torch.ops.load_library(str(extension))
    ops = torch.ops.sglang_v41_a3_g4
    generator = torch.Generator().manual_seed(510748)
    wide = torch.randn((ROWS, HEADS * TP_SIZE, HEAD_DIM), dtype=torch.bfloat16, generator=generator).npu()
    local = wide[:, :HEADS].contiguous()
    sink = torch.linspace(-1, 1, steps=HEADS * TP_SIZE, dtype=torch.float32, device="npu")
    incoming = torch.empty((TP_SIZE, LOCAL_ROWS, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    pack = torch.empty((LOCAL_ROWS, TP_SIZE, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    outgoing = torch.empty_like(incoming)
    pack_q = lambda: pack.copy_(incoming.permute(1, 0, 2, 3))
    restore = lambda: outgoing.copy_(pack.permute(1, 0, 2, 3))
    pack_q()
    restore()
    result = {"scope": "Same production donor library and exact causal layout geometry with deterministic synthetic Q/KV. TP communication is represented separately by a captured real step.",
              "extension_sha256": sha256(extension.read_bytes()).hexdigest(),
              "torch": torch.__version__, "torch_npu": torch_npu.__version__,
              "packing_median_ms": {"query": median(timed(pack_q, 24)), "output": median(timed(restore, 24))},
              "cases": []}
    for end in endpoint:
        for ratio in (1, 2):
            result["cases"].append(test_case(ops, wide, local, sink, end, ratio))
            print(f"measured prefix end {end}, ratio {ratio}", file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("--endpoint", type=int, nargs="+", choices=ENDPOINTS, default=ENDPOINTS)
    args = parser.parse_args()
    with torch.inference_mode():
        print(json.dumps(probe(args.extension, args.endpoint), indent=2, allow_nan=False))
