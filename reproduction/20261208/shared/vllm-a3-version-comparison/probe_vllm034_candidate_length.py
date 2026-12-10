"""Isolate A3 QLI candidate-length metadata in the fixed vLLM image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op


PLUGIN = "cf07e4724d00e06fa063f48645611b70070012237d3464cdff45673fef3af88c"
PLUGIN_ROOT = Path("/vllm-workspace/vllm-ascend/vllm_ascend")
QLI = "_C_ascend::npu_quant_lightning_indexer_v3"
SPARSE_META = "_C_ascend::npu_quant_sparse_lightning_indexer_metadata"
TOPK = 512
BLOCKS = 2048
BLOCK_WIDTH = 8


def load():
    plugin, = PLUGIN_ROOT.glob("vllm_ascend_C*.so")
    if sha256(plugin.read_bytes()).hexdigest() != PLUGIN:
        raise ValueError("The operator registration binary differs from the pinned vLLM image")
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert enable_custom_op()
    actual = {function: str(torch._C._dispatch_find_schema_or_throw(function, "").schema())
              for function in (QLI, SPARSE_META)}
    assert all("candidate_block_length" in schema for schema in actual.values())
    assert actual[QLI].endswith(" -> (Tensor, Tensor, Tensor, Tensor)")
    return actual


def abba(arms, repeats=8):
    times = {name: [] for name in arms}
    for name in ("indices_only", "valid_lengths", "valid_lengths", "indices_only"):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(repeats):
            arms[name]()
        end.record()
        end.synchronize()
        times[name].append(begin.elapsed_time(end) / repeats)
    return {name: {"per_call_ms": samples, "median_ms": median(samples)} for name, samples in times.items()}


def compare(contexts, q, k, weights, qscale, kscale, table):
    op = torch.ops._C_ascend
    compressed = [length // 2 for length in contexts]
    device = q.device
    common = {
        "cu_seqlens_q": torch.tensor([0, 5, 10, 15, 20], dtype=torch.int32, device=device),
        "seqused_k": torch.tensor(compressed, dtype=torch.int32, device=device),
        "cmp_residual_k": torch.tensor([length % 2 for length in contexts], dtype=torch.int32, device=device),
        "max_seqlen_q": 5,
        "layout_q": "TND", "layout_k": "PA_BBND", "mask_mode": 3, "cmp_ratio": 2,
    }
    metadata_shape = (32, 1, 128, TOPK, 2)
    meta_shape_args = {"batch_size": 4, "max_seqlen_k": max(compressed), **common}
    general = op.npu_quant_lightning_indexer_v2_metadata(*metadata_shape, **meta_shape_args)
    qli_args = (q, k, weights, qscale, kscale, TOPK, 2)
    kwargs = {"block_table": table, "candidate_topk_blocks": BLOCKS,
              "candidate_block_size": BLOCK_WIDTH, **common}
    _, _, indices, counts = op.npu_quant_lightning_indexer_v3(
        *qli_args, candidate_mode=1, metadata=general, **kwargs,
    )
    assert tuple(indices.shape) == (20, 1, BLOCKS) and tuple(counts.shape) == (20, 1)
    host_counts = counts.reshape(-1).cpu().tolist()
    assert all(0 < c <= BLOCKS for c in host_counts)

    def make_sparse():
        return op.npu_quant_sparse_lightning_indexer_metadata(
            *metadata_shape, candidate_block_length=counts, **meta_shape_args,
        )

    def execute(metadata, candidate_length=None):
        return op.npu_quant_lightning_indexer_v3(
            *qli_args, candidate_mode=2, candidate_topk_index=indices,
            candidate_block_length=candidate_length, metadata=metadata, **kwargs,
        )[0]

    sparse = make_sparse()
    first = execute(general)
    second = execute(sparse, counts)
    assert tuple(first.shape) == tuple(second.shape) == (20, 1, TOPK)
    assert torch.all(first >= 0).item() and torch.all(second >= 0).item()
    differing = int((first != second).sum().item())
    set_differences = sum(len(set(before) ^ set(after))
                          for before, after in zip(first.reshape(20, TOPK).cpu().tolist(),
                                                   second.reshape(20, TOPK).cpu().tolist()))
    result = {
        "input_context_tokens": contexts, "compressed_key_rows": compressed,
        "native_candidate_lengths": host_counts,
        "output_shape": [20, 1, TOPK],
        "differing_output_indices": differing,
        "set_symmetric_difference_total": set_differences,
        "ordered_indices_exact": differing == 0,
    }
    if differing == 0:
        torch.npu.synchronize()
        result["consumer_only"] = abba({
            "indices_only": lambda: execute(general),
            "valid_lengths": lambda: execute(sparse, counts),
        })
        result["consumer_with_production_metadata"] = abba({
            "indices_only": lambda: execute(general),
            "valid_lengths": lambda: execute(make_sparse(), counts),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    schemas = load()
    torch.manual_seed(1804)
    device = "npu:0"
    q = torch.randint(-96, 97, (20, 32, 128), dtype=torch.int8, device=device)
    # The captured graph has this physical K capacity. Fill the participating
    # pages only; every valid page ID in the batch table lies in the written slice.
    pages = 25096
    page_size = 128
    written_pages = 2200
    k = torch.empty((pages, page_size, 1, 128), dtype=torch.int8, device=device)
    k[:written_pages] = torch.randint(-96, 97, (written_pages, page_size, 1, 128),
                                     dtype=torch.int8, device=device)
    weights = torch.rand((20, 32), dtype=torch.float16, device=device)
    qscale = (torch.rand((20, 32), dtype=torch.float16, device=device) + 1) / 100
    kscale = torch.full((pages, page_size, 1), 0.013, dtype=torch.float16, device=device)
    table = torch.zeros((4, 2112), dtype=torch.int32, device=device)
    for i in range(4):
        table[i, :540] = torch.arange(1 + i * 540, 1 + (i + 1) * 540, dtype=torch.int32, device=device)
    cases = [
        compare([131282, 131312, 131149, 131109], q, k, weights, qscale, kscale, table),
        compare([8192, 16384, 32768, 65536], q, k, weights, qscale, kscale, table),
    ]
    data = {
        "scope": "固定 vLLM Ascend 0.34 镜像，单逻辑 910C，形状来自冷128K设备图，数据为数值夹具。",
        "operator_binary_sha256": PLUGIN, "registered_schemas": schemas,
        "qb": [20, 32, 128], "k_cache": [pages, 128, 1, 128],
        "cases": cases,
    }
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    if not all(row["ordered_indices_exact"] for row in cases):
        raise SystemExit("Candidate-length provider did not reproduce ordered indices")


if __name__ == "__main__":
    main()
