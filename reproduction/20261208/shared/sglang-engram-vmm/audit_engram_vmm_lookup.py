"""Verify the complete 16-rank Engram backend comparison and summarize ABBA timings."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median


TABLE_BYTES = 553_648_128
MODES = ("uniform", "hot")
BACKENDS = ["registered", "vmm"]


def decode(raw):
    decoder = json.JSONDecoder()
    for line in raw.decode().splitlines():
        line = line.strip()
        if not line or line.startswith("HOST_VMM_PHYSICAL "):
            continue
        while line:
            row, end = decoder.raw_decode(line)
            yield row
            line = line[end:].lstrip()


def audit(raw, exit_status):
    if exit_status != 0:
        raise ValueError("The device run did not complete")
    placements = {}
    cases = {(mode, concurrent): {} for mode in MODES for concurrent in (False, True)}
    count = 0
    for row in decode(raw):
        if "placement_node" in row:
            assert "registered_pages" not in placements and row["placement_node"] == 0
            placements["registered_pages"] = row["page_counts"]
            continue
        if "vmm_owner_numa_maps" in row:
            assert "vmm_pages" not in placements and row["table_bytes"] == TABLE_BYTES
            placements["vmm_pages"] = {
                node: int(pages) for node, pages in re.findall(r"\b(N\d+)=(\d+)\b", row["vmm_owner_numa_maps"])
            }
            continue
        mode, concurrent, rank = row["layout"], row["concurrent"], row["rank"]
        case = cases[(mode, concurrent)]
        assert rank not in case and row["bitwise_equal"] and row["lookups"] == 196_608
        assert row["table_bytes"] == TABLE_BYTES and row["backend_order"] == BACKENDS
        assert len(row["abba_stream_ms"]) == len(row["stream_ms"]) == 2
        for observations, estimate in zip(row["abba_stream_ms"], row["stream_ms"], strict=True):
            assert len(observations) == 2 and all(t > 0 and isfinite(t) for t in observations)
            assert isclose(median(observations), estimate, abs_tol=1e-10)
        case[rank] = row
        count += 1
    assert placements.keys() == {"registered_pages", "vmm_pages"} and count == 34
    summary = {}
    for (mode, concurrent), ranks in cases.items():
        assert set(ranks) == (set(range(16)) if concurrent else {0})
        arms = list(zip(*(row["stream_ms"] for row in ranks.values()), strict=True))
        slowest = [max(arm) for arm in arms]
        summary.setdefault(mode, {})["16_ranks" if concurrent else "one_rank"] = {
            "median_stream_ms": [median(arm) for arm in arms],
            "slowest_stream_ms": slowest,
            "vmm_change_percent": 100 * (slowest[1] / slowest[0] - 1),
        }
    return {
        "scope": "固定 SGLang CANN 9.2.0 镜像，528 MiB 等值 INT8/E8M0 表，现有 Triton 查表内核。",
        "raw_stdout_sha256": sha256(raw).hexdigest(), "backend_order": BACKENDS,
        "bitwise_verified_rank_cases": count, "owner_numa_placement": placements, "summary": summary,
        "records": [row for case in cases.values() for _, row in sorted(case.items())],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_output", type=Path)
    parser.add_argument("exit_status", type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.device_output.read_bytes(), args.exit_status), ensure_ascii=False, indent=2))
