"""Measure the two fused kernels separately and test an allocation-neutral Torch alternative."""

import inspect
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
from sglang.srt.hardware_backend.npu.utils import init_npu_backend

from probe_sglang_qli_virtual_pages import fixture
from probe_sglang_qli_fused_page_tables import measure
import qli_virtual_page_tables as fused
import qli_virtual_pages_baseline as reference
import qli_virtual_pages_native_rank as native_rank


def metric(rows, end, blocks):
    candidates, table = fixture(rows, end, blocks)
    candidates, table = candidates.npu(), table.npu()
    arms = [lambda: reference.virtual_pages(candidates, table, end),
            lambda: native_rank.virtual_pages(candidates, table, end)]
    baseline, proposed = [arm() for arm in arms]
    for field in ("logical", "physical", "virtual_candidates", "used_keys", "cu_query"):
        assert torch.equal(getattr(baseline, field), getattr(proposed, field)), field
    assert baseline.group_capacity == proposed.group_capacity
    rec = {"rows": rows, "end": end, "candidate_blocks": blocks, "exact": True}
    times = [[], []]
    for order in ((0, 1), (1, 0)) * 6:
        for arm in order:
            times[arm].append(measure(arms[arm]))
    rec.update(baseline_ms=median(times[0]), native_rank_ms=median(times[1]))
    if rows != 2048:
        return rec

    # Reuse the exact prefix-building statements in the reference probe.
    source = inspect.getsource(reference.virtual_pages)
    before = source[:source.index("    ordinals = ")]
    namespace = vars(reference).copy()
    exec(before + "    return bitmap, ranks\n", namespace)
    bitmap, ranks = namespace["virtual_pages"](candidates, table, end)
    groups, pages = ranks.shape
    cap = baseline.group_capacity
    logical = torch.empty_like(baseline.logical)
    physical = torch.empty_like(baseline.physical)
    mapped = torch.empty_like(baseline.virtual_candidates)
    tile = 2048
    tiles_per_group = triton.cdiv(pages, tile)

    def write_tables():
        fused._write_tables[(groups * tiles_per_group,)](
            bitmap, ranks, table, logical, physical, pages, cap, bitmap.stride(0), tiles_per_group, tile
        )

    def map_candidates():
        fused._write_virtual_candidates[(triton.cdiv(rows * blocks, tile),)](
            candidates, ranks, mapped, rows, pages, end, blocks, tile
        )

    write_tables()
    map_candidates()
    torch.npu.synchronize()
    assert torch.equal(logical, baseline.logical)
    assert torch.equal(physical, baseline.physical)
    assert torch.equal(mapped, baseline.virtual_candidates)
    records = [[], []]
    parts = [write_tables, map_candidates]
    for order in ((0, 1), (1, 0)) * 3:
        for arm in order:
            records[arm].append(measure(parts[arm]))
    rec.update(fused_allocate_tables_ms=median(records[0]), fused_map_candidates_ms=median(records[1]))
    return rec


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    init_npu_backend()
    results = [metric(32, 17411, 128), metric(2048, 196608, 2048), metric(2048, 262144, 2048)]
    Path("page-tables-attribution.json").write_text(json.dumps(results, indent=2) + "\n")
    for row in results:
        print(json.dumps(row), flush=True)
