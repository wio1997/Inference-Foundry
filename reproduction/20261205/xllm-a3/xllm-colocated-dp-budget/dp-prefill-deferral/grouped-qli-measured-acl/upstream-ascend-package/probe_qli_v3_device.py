"""Verify QLI V3 producer/consumer results and changed inputs on Ascend A3."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


PAGE = 128
HEADS = 32
DIMENSION = 128
TOPK = 512
BLOCK = 8
WIDTH = 5
SLOTS = 4


def verify(ratio, context):
    ops = torch.ops.xllm_kernel
    device = torch.device("npu:0")
    pages = (context + PAGE - 1) // PAGE
    capacity = min(2048, (context + BLOCK - 1) // BLOCK)
    query = torch.ones((SLOTS * WIDTH, HEADS, DIMENSION), dtype=torch.int8, device=device)
    weights = torch.ones((SLOTS * WIDTH, HEADS), dtype=torch.float16, device=device)
    keys = torch.ones((pages, PAGE, 1, DIMENSION), dtype=torch.int8, device=device)
    # Logical key scales increase strictly, even though physical pages are reversed.
    logical_scales = torch.arange(1, pages * PAGE + 1, dtype=torch.float32).half()
    key_scales = logical_scales.reshape(pages, PAGE, 1).flip(0).npu()
    offsets = torch.arange(SLOTS + 1, dtype=torch.int32, device=device) * WIDTH
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=device).repeat(SLOTS, 1)
    lengths = torch.zeros((SLOTS,), dtype=torch.int32, device=device)

    def launch():
        committed = torch.div(lengths, ratio, rounding_mode="floor")
        residual = lengths.remainder(ratio) if ratio == 2 else None
        common = (query, keys, weights, weights, key_scales, offsets, committed, residual, table)
        dense = ops.quant_lightning_indexer_v2_metadata_va(
            offsets, committed, residual, HEADS, DIMENSION, TOPK, WIDTH, pages * PAGE, ratio,
        )
        _, candidates, counts = ops.quant_lightning_indexer_v3(
            *common, dense, None, None, TOPK, WIDTH, ratio, 1, capacity, BLOCK,
        )
        sparse = ops.quant_sparse_lightning_indexer_metadata(
            offsets, committed, residual, counts, HEADS, DIMENSION, TOPK, WIDTH, pages * PAGE, ratio,
        )
        selected, _, _ = ops.quant_lightning_indexer_v3(
            *common, sparse, candidates, counts, TOPK, WIDTH, ratio, 2, capacity, BLOCK,
        )
        return selected, counts

    def check(output, raw_lengths):
        selected, counts = output
        picked = selected.cpu().reshape(SLOTS, WIDTH, TOPK)
        counts = counts.cpu().reshape(SLOTS, WIDTH)
        if torch.any(counts < 0) or torch.any(counts > capacity):
            raise ValueError("Candidate counts exceed the producer's output capacity")
        for slot, raw in enumerate(raw_lengths):
            for row in range(WIDTH):
                end = max(0, (raw - WIDTH + 1 + row) // ratio)
                keys = picked[slot, row]
                actual = keys[keys >= 0].sort().values
                label = f"C{ratio} slot {slot}, row {row}, raw length {raw}"
                size = min(TOPK, end)
                if context <= 2048:
                    expected = torch.arange(end - size, end, dtype=torch.int32)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=label)
                else:
                    # FP16 rounds some large scores to the same value.
                    if actual.numel() != size or actual.unique().numel() != size or torch.any(actual >= end):
                        raise ValueError(f"Unexpected count or causal keys for {label}")
                    expected_scores = logical_scales[:end].topk(size).values.sort().values
                    selected_scores = logical_scales[actual.long()].sort().values
                    torch.testing.assert_close(selected_scores, expected_scores, atol=0, rtol=0, msg=label)
            if raw == 0:
                torch.testing.assert_close(counts[slot], torch.zeros_like(counts[slot]), atol=0, rtol=0)

    if context == 1024:
        initial = [context * ratio, 769 * ratio + ratio - 1, 512 * ratio, 129 * ratio]
        changed = [0, 513 * ratio + ratio - 1, 0, 257 * ratio]
    else:
        initial = [context * ratio, (context - 15) * ratio + ratio - 1, context // 2 * ratio, 129 * ratio]
        changed = [0, (context - 7) * ratio + ratio - 1, 0, (context // 2 - 9) * ratio]
    print(json.dumps({"ratio": ratio, "stage": "eager"}), flush=True)
    for values in (initial, changed):
        lengths.copy_(torch.tensor(values, dtype=torch.int32))
        check(launch(), values)
    lengths.copy_(torch.tensor(initial, dtype=torch.int32))
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        launch()
    stream.synchronize()
    print(json.dumps({"ratio": ratio, "stage": "capture"}), flush=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = launch()
    for values in (initial, changed, [0] * SLOTS, initial):
        lengths.copy_(torch.tensor(values, dtype=torch.int32))
        torch.npu.synchronize()
        print(json.dumps({"ratio": ratio, "stage": "replay", "lengths": values}), flush=True)
        graph.replay()
        torch.npu.synchronize()
        check(captured, values)
    return {"ratio": ratio, "context": context, "query_width": WIDTH, "query_slots": SLOTS,
            "eager_cases": 2, "aclgraph_replays": 4, "exact_selected_keys": context <= 2048,
            "causal_topk_scores_match": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding", type=Path)
    parser.add_argument("--ratio", type=int, choices=(1, 2), required=True)
    parser.add_argument("--context", type=int, choices=(1024, 32784), default=1024)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("The probe requires one logical device")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.ops.load_library(str(args.binding.resolve(strict=True)))
    torch.ops.xllm_kernel.prepare_ascendc_v41_indexer()
    with torch.inference_mode():
        print(json.dumps(verify(args.ratio, args.context)), flush=True)
