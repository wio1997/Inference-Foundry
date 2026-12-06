"""Compare fused virtual-page metadata with the real SGLang QLI preparation."""
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
from sglang.srt.hardware_backend.npu.utils import init_npu_backend

from probe_sglang_qli_virtual_pages import fixture
import qli_virtual_pages as candidate
import qli_virtual_pages_baseline as reference


def measure(call):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    value = call()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end)


def check(rows, end, blocks, *, all_invalid=False):
    candidates, table = fixture(rows, end, blocks)
    if all_invalid:
        candidates.fill_(-1)
    candidates, table = candidates.npu(), table.npu()
    arms = [lambda: reference.virtual_pages(candidates, table, end),
            lambda: candidate.virtual_pages(candidates, table, end)]
    old, new = [fn() for fn in arms]
    for field in ("logical", "physical", "virtual_candidates", "used_keys", "cu_query"):
        assert torch.equal(getattr(old, field), getattr(new, field)), field
    assert old.group_capacity == new.group_capacity
    times = [[], []]
    for order in ((0, 1), (1, 0)) * 5:
        for arm in order:
            times[arm].append(measure(arms[arm]))
    record = {
        "rows": rows, "end": end, "candidate_blocks": blocks,
        "all_candidates_invalid": all_invalid, "matched_all_metadata": True,
        "old_ms_median": median(times[0]), "fused_ms_median": median(times[1]),
        "samples_per_arm": len(times[0]),
    }
    print(json.dumps(record), flush=True)
    return record


if __name__ == "__main__":
    assert candidate._TRITON_PAGE_TABLES and reference.virtual_pages is not candidate.virtual_pages
    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    init_npu_backend()
    results = [
        check(20, 16402, 128, all_invalid=True),
        check(32, 17411, 128),
        check(2048, 196608, 2048),
        check(2048, 262144, 2048),
        check(2048, 262137, 2048),
    ]
    Path("fused-page-tables-device.json").write_text(json.dumps(results, indent=2) + "\n")
