"""Exercise the rebuilt V4.1 attention binding on one assigned 910C device."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401


PAGE = 128
INDEX_DIM = 128
INDEX_HEADS = 64
COMMITTED = 768
TOPK = 512


def probe_indexer(ops, ratio, offsets, device):
    pages = COMMITTED // PAGE
    query = torch.ones((1, INDEX_HEADS, INDEX_DIM), dtype=torch.int8, device=device)
    key = torch.ones((pages, PAGE, 1, INDEX_DIM), dtype=torch.int8, device=device)
    weights = torch.ones((1, INDEX_HEADS), dtype=torch.float16, device=device)
    q_scale = torch.ones_like(weights)
    k_scale = (1 + torch.arange(COMMITTED, dtype=torch.float32) / 1024).reshape(pages, PAGE, 1)
    k_scale = k_scale.to(device=device, dtype=torch.float16)
    lengths = torch.tensor([COMMITTED], dtype=torch.int32, device=device)
    residual = torch.tensor([1], dtype=torch.int32, device=device) if ratio == 2 else None
    table = torch.arange(pages, device=device, dtype=torch.int32)[None]
    metadata = ops.quant_lightning_indexer_v2_metadata(
        offsets, lengths, residual, INDEX_HEADS, INDEX_DIM, TOPK, 1, COMMITTED, ratio,
    )
    ids, _ = ops.quant_lightning_indexer_v2(
        query, key, weights, q_scale, k_scale, offsets, lengths, residual, table,
        metadata, None, TOPK, 1, ratio, 3, 128, 8,
    )
    actual = sorted(ids.cpu().flatten().tolist())
    if actual != list(range(COMMITTED - TOPK, COMMITTED)):
        raise ValueError(f"C{ratio} indexer differs from the monotonic CPU reference")
    return {"compression_ratio": ratio, "selected": len(actual), "exact_ranked_set": True}


def probe_mla(ops, device):
    heads, dim, width, ratio = 16, 512, 5, 2
    cache_rows = COMMITTED * ratio
    query = torch.zeros((width, heads, dim), dtype=torch.bfloat16, device=device)
    cache = torch.full((cache_rows // PAGE, PAGE, 1, dim), 1.25, dtype=torch.bfloat16, device=device)
    compressed = torch.full((COMMITTED // PAGE, PAGE, 1, dim), 1.25, dtype=torch.bfloat16, device=device)
    table = torch.arange(cache_rows // PAGE, dtype=torch.int32, device=device)[None]
    cmp_table = torch.arange(COMMITTED // PAGE, dtype=torch.int32, device=device)[None]
    picks = torch.arange(TOPK, dtype=torch.int32, device=device)[None, None].repeat(width, 1, 1)
    offsets = torch.tensor([0, width], dtype=torch.int32, device=device)
    used = torch.tensor([cache_rows], dtype=torch.int32, device=device)
    cmp_used = torch.tensor([COMMITTED], dtype=torch.int32, device=device)
    residual = torch.zeros(1, dtype=torch.int32, device=device)
    # Tiling requires the per-head sink. A sufficiently low finite sink logit
    # has negligible weight, so attention over constant V still returns 1.25.
    sinks = torch.full((heads,), -1.0e9, dtype=torch.float32, device=device)
    meta = ops.sparse_flash_mla_metadata(
        offsets, used, cmp_used, residual, heads, dim, width, cache_rows, COMMITTED, TOPK, ratio, PAGE,
    )
    raw_meta = meta.cpu().contiguous()
    print(json.dumps({"mla_metadata_nonzero_words": int(raw_meta.count_nonzero()),
                      "mla_metadata_sha256": hashlib.sha256(raw_meta.numpy().tobytes()).hexdigest()}),
          file=sys.stderr, flush=True)
    result = ops.sparse_flash_mla(
        query, cache, table, offsets, used, compressed, cmp_table, picks, cmp_used,
        residual, sinks, meta, dim ** -0.5, ratio, PAGE,
    )
    if not torch.equal(result, torch.full_like(query, 1.25)):
        raise ValueError("Compressed Sparse MLA does not reproduce constant value rows")
    return {"query_width": width, "compression_ratio": ratio, "context_rows": cache_rows,
            "compressed_rows": COMMITTED, "heads": heads, "head_dim": dim, "exact_output": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        raise ValueError("The probe requires exactly one mapped logical device")
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.binding.resolve(strict=True)))
    ops = torch.ops.xllm_kernel
    ops.prepare_ascendc_v41_indexer()
    ops.prepare_ascendc_v41_mla()
    device = torch.device("npu:0")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device=device)
    report = {"binding_sha256": hashlib.sha256(args.binding.read_bytes()).hexdigest(),
              "qli": [probe_indexer(ops, ratio, offsets, device) for ratio in (1, 2)]}
    print(json.dumps({"completed_qli": report["qli"]}), file=sys.stderr, flush=True)
    report["mla"] = probe_mla(ops, device)
    torch.npu.synchronize()
    print(json.dumps(report, indent=2))
