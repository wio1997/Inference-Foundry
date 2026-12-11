"""Reduce the production wide48 policy's true device receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def collect(root):
    cases = []
    for case, active_ranks in ((1,16),(2,8)):
        status = int((root / f"case-{case}.exit").read_text())
        if status:
            cases.append({"case":case,"active_rank_count":active_ranks,"exit_code":status,
                          "verified_runtime_comparison":False})
            continue
        paths = [root / "results" / f"case-{case}-rank-{rank:02d}.json" for rank in range(16)]
        raw = [path.read_bytes() for path in paths]
        records = [json.loads(data) for data in raw]
        assert [row["rank"] for row in records] == list(range(16))
        assert all(row["active_sender_ranks"] == active_ranks and row["max_local_call_rows"] == 3072 for row in records)
        assert all(row["device_storage_bits_equal_to_precounted"] for row in records)
        assert sum(row["rows"] == 0 for row in records) == 16-active_ranks
        first = records[0]
        fields = ("runtime_received","runtime_dispatch","binding_sha256","owner_counts_sha256","source_sha256","torch_npu")
        pins = {name:first[name] for name in fields}
        assert all(row[key] == expected for row in records for key,expected in pins.items())
        arms = ("runtime_counts_and_dispatch","precounted_dispatch")
        assert all(len(row["synchronized_host_ms"][arm]) == 8 for row in records for arm in arms)
        timing = {arm:[max(row["synchronized_host_ms"][arm][i] for row in records) for i in range(8)] for arm in arms}
        added = median(a-b for a,b in zip(*(timing[arm] for arm in arms)))
        cases.append({"case":case,"active_rank_count":active_ranks,"inactive_rank_count":16-active_ranks,
                      "dispatch_path":"whole" if len(pins["runtime_dispatch"])==1 else "split",
                      "storage_equal_ranks":16,"median_host_ms_slowest_rank":{k:median(v) for k,v in timing.items()},
                      "paired_runtime_overhead_ms":added,
                      "rank_receipt_sha256":[sha256(data).hexdigest() for data in raw],**pins})
    return {"scope":"Actual deployed wide48 owner functions and EP16 CANN dispatch. Synthetic W8A8 weights/routes, no engine timing.",
            "cases":cases}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(collect(p.parse_args().root),indent=2,allow_nan=False))
