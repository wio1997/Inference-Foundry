"""Test DeepInfer's query layout against grouped queries with the same causal ends."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # Register the NPU backend.

from probe_mode3_provider_pair import GLOBALS, ROWS, TOPK, chronological, digest


WIDTHS = (2048, 512, 128, 1)
PROVIDER_BINDING = "4c441796b746ca0bb762c5ce8dcb6b6006f82021971f064b832862fe613f2465"


def prepare(ops, tensors, causal_end, width):
    device = tensors["q"].device
    grouped = width > 1
    groups = ROWS // width
    raw_ends = torch.arange(causal_end - ROWS + width, causal_end + 1, width, dtype=torch.int32)
    offsets = torch.arange(0, ROWS + 1, width, dtype=torch.int32).to(device)
    lengths = raw_ends.div(2, rounding_mode="floor").to(device)
    residual = raw_ends.remainder(2).to(device) if grouped else None
    table = tensors["table"].repeat(groups, 1) if groups > 1 else tensors["table"]
    geometry = dict(cu_seqlens_q=offsets, seqused_k=lengths, cmp_residual_k=residual,
                    max_seqlen_q=width, layout_q="TND", layout_k="PA_BBND",
                    mask_mode=3 if grouped else 0, cmp_ratio=2 if grouped else 1)
    metadata = ops.npu_quant_lightning_indexer_v2_metadata(
        32, 1, 128, TOPK, 2, batch_size=groups, max_seqlen_k=causal_end // 2, **geometry,
    )

    def invoke():
        return ops.npu_quant_lightning_indexer_v3(
            tensors["q"], tensors["key"], tensors["weights"], tensors["q_scale"], tensors["key_scale"],
            TOPK, 2, block_table=table, metadata=metadata, candidate_mode=3,
            candidate_topk_blocks=0, candidate_block_size=8, **geometry,
        )[0]

    return invoke


def compare_case(ops, tensors, global_end, reference):
    causal_end = global_end - 6144
    invoke = {width: prepare(ops, tensors, causal_end, width) for width in WIDTHS}
    previous = {}
    timing = {width: [] for width in WIDTHS}
    for width in WIDTHS:
        previous[width] = invoke[width]().cpu()
        assert previous[width].shape == (ROWS, 1, TOPK) and previous[width].dtype == torch.int32
        invoke[width]()

    for i in range(len(WIDTHS)):
        for width in WIDTHS[i:] + WIDTHS[:i]:
            torch.npu.synchronize()
            start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(4):
                invoke[width]()
            stop.record()
            stop.synchronize()
            timing[width].append(start.elapsed_time(stop) / 4)

    expected = chronological(reference, causal_end)
    counts = ((torch.arange(causal_end - ROWS + 1, causal_end + 1, dtype=torch.int32) // 2)
              .reshape(ROWS, 1, 1))
    results = []
    for width in WIDTHS:
        raw = previous[width]
        raw_oob = (raw < -1) | (raw >= counts)
        final = chronological(raw, causal_end)
        mismatch = final != expected
        assert all(t > 0 for t in timing[width])
        results.append({
            "query_group_width": width,
            "device_ms": timing[width],
            "median_device_ms": median(timing[width]),
            "raw_order_equal_to_sglang": torch.equal(raw, reference),
            "raw_order_equal_to_deepinfer_grouped": torch.equal(raw, previous[2048]),
            "repeat_raw_order_equal": torch.equal(raw, invoke[width]().cpu()),
            "entries_outside_causal_end": int(raw_oob.sum().item()),
            "different_finalized_entries_to_sglang": int(mismatch.sum().item()),
            "different_finalized_rows_to_sglang": int(mismatch.any(dim=-1).sum().item()),
        })
        print(json.dumps({"global_end": global_end, **results[-1]}), flush=True)
    return {"global_end": global_end, "causal_end": causal_end, "by_query_group_width": results}


def main(fixture, reference, output):
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    binding = importlib.import_module("vllm_ascend.vllm_ascend_C")
    assert Path(binding.__file__).parent == Path("/provider/vllm_ascend")
    assert digest(Path(binding.__file__)) == PROVIDER_BINDING
    tensors = {key: val.npu() for key, val in torch.load(fixture, weights_only=True, map_location="cpu").items()}
    indices = torch.load(reference, weights_only=True, map_location="cpu")
    with torch.inference_mode():
        cases = [compare_case(torch.ops._C_ascend, tensors, end, indices[str(end)]) for end in GLOBALS]
    report = {
        "scope": "Single logical 910C, native QLI V3 mode 3 scoring only on the shared INT8 fixture. The singleton path uses DeepInfer's per-query compressed lengths with mask 0; grouped paths use mask 3 and ratio 2. Geometry preparation is outside timing.",
        "fixture_sha256": digest(fixture), "sglang_indices_sha256": digest(reference),
        "device_name": torch.npu.get_device_name(0), "provider_binding_sha256": PROVIDER_BINDING,
        "query_rows": ROWS, "cases": cases,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.fixture, args.reference, args.output)
