"""Check boundary handling on CPU and compare native outputs on A3."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import median
import time

import torch

from grouped_prefill_qli import grouped_operations, grouped_score, make_plan


def check_cpu():
    positions = torch.tensor([2, 3, 4, 5, 12, 13, -1, 0, 1, 2, 3, 4, 5], dtype=torch.int32)
    lengths = ((positions + 1) // 2).clamp(min=0)
    offsets = torch.tensor([0] * 7 + [10] * 4 + [20] * 2, dtype=torch.int32)
    tables = torch.zeros((len(positions), 7), dtype=torch.int32)
    tables[3, 0] = 1  # A visible page changes midway through the first range.
    tables[8, 6] = 1  # An invisible page can change without splitting.
    plan = make_plan(tables, lengths, positions, offsets, page_size=2, ratio=2, max_k=14)
    assert plan == ([0, 3, 4, 6, 7, 11], [2, 3, 5, 6, 10, 12], [5, 6, 14, 0, 4, 6], 4), plan
    for left, right, raw_end in zip(*plan[:3], strict=True):
        for row in range(left, right + 1):
            assert (raw_end - right + row) // 2 == lengths[row].item()
            count = (lengths[row].item() + 1) // 2
            assert torch.equal(tables[right, :count], tables[row, :count])
    mismatch = lengths.clone()
    mismatch[1] += 1
    assert make_plan(tables, mismatch, positions, offsets, 2, 2, 14) is None
    assert make_plan(tables, lengths, positions, offsets, 2, 2, 6) is None
    assert make_plan(tables, lengths, positions, torch.arange(len(positions)), 2, 2, 14) is None
    print(json.dumps({"cpu_boundary_fixture": "passed", "query_rows": len(positions)}), flush=True)


def compare(name, source, segments, altered_row):
    page_size = source["key"].shape[1]
    rows = sum(count for _, count, _ in segments)
    positions = torch.tensor([pos + row for pos, count, _ in segments for row in range(count)], dtype=torch.int32)
    if name == "ragged-cp-mirror":
        positions[379] = -1
        positions[380] = -1
    lengths = ((positions + 1) // 2).clamp(min=0)
    offsets = torch.tensor([0 if req == 0 else 129000 for _, count, req in segments for _ in range(count)],
                           dtype=torch.int32)
    table_host = torch.cat([source["table"].roll(req, dims=1).repeat(count, 1) for _, count, req in segments])
    if altered_row is not None:
        table_host[altered_row:altered_row + 4, :2] = table_host[altered_row:altered_row + 4, :2].flip(1)
    positions, lengths, offsets, table = [t.npu() for t in (positions, lengths, offsets, table_host)]
    q, weights, q_scale = (source[k][:rows].npu() for k in ("q", "weights", "q_scale"))
    key, key_scale = (source[k].npu() for k in ("key", "key_scale"))
    ops = torch.ops._C_ascend
    topk = 512
    max_k = page_size * source["table"].shape[1]
    kwargs = dict(heads=32, dim=128, topk=topk, ratio=2, max_k=max_k)
    start = time.perf_counter()
    cache = {}
    group = grouped_operations(key, table, lengths, positions, offsets, cache, **kwargs)
    torch.npu.synchronize()
    planning_ms = (time.perf_counter() - start) * 1000
    assert group is not None
    assert grouped_operations(key, table, lengths, positions, offsets, cache, **kwargs) is group
    cu = torch.arange(rows + 1, device=q.device, dtype=torch.int32)
    geometry = dict(cu_seqlens_q=cu, seqused_k=lengths, max_seqlen_q=1,
                    layout_q="TND", layout_k="PA_BBND", mask_mode=0, cmp_ratio=1)
    metadata = ops.npu_quant_lightning_indexer_v2_metadata(32, 1, 128, topk, 2, batch_size=rows,
                                                         max_seqlen_k=max_k, **geometry)

    def original():
        return ops.npu_quant_lightning_indexer_v3(
            q, key, weights, q_scale, key_scale, topk, 2, block_table=table, metadata=metadata,
            candidate_mode=3, candidate_topk_blocks=0, candidate_block_size=8, **geometry,
        )[0]

    def grouped():
        return grouped_score(q, key, weights, q_scale, key_scale, topk, 0, 8, group)[0]

    raw, candidate = original().cpu(), grouped().cpu()
    differences = int((raw != candidate).sum().item())
    samples = {label: [] for label in ("singleton", "grouped")}
    for label, run in [("singleton", original), ("grouped", grouped), ("grouped", grouped), ("singleton", original)]:
        torch.npu.synchronize()
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            run()
        end.record()
        end.synchronize()
        samples[label].append(start.elapsed_time(end) / 5)
    return {"case": name, "rows": rows, "groups": group[-1], "max_group_width": group[2]["max_seqlen_q"],
            "max_compressed_prefix": group[-2], "raw_index_differences": differences,
            "first_plan_and_metadata_ms": planning_ms,
            "device_ms": {name: median(values) for name, values in samples.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_cpu()
    if args.fixture:
        import torch_npu  # Register the NPU backend.

        importlib.import_module("vllm_ascend.vllm_ascend_C")
        assert torch.npu.device_count() == 1 and args.output is not None
        torch.npu.set_device(0)
        torch.empty(1, device="npu")
        source = torch.load(args.fixture, map_location="cpu", weights_only=True)
        with torch.inference_mode():
            cases = [
                compare("ragged-cp-mirror", source,
                        [(128000, 381, 0), (131925, 387, 0), (245902, 691, 1), (254928, 589, 1)], None),
                compare("yoco-suffix-and-page-break", source,
                        [(250143, 137, 0), (253014, 89, 0), (254571, 139, 1)], 192),
            ]
        args.output.write_text(json.dumps({"cases": cases}, indent=2) + "\n")
        assert all(case["raw_index_differences"] == 0 for case in cases), cases
