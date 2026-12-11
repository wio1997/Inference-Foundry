"""Summarize warmed production-counter comparisons on an EP16 node."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(root):
    versions = ("existing_first","combined","existing_repeat")
    cases = []
    for case,wanted_inactive in ((1,0),(2,8)):
        status = root / f"case-{case}.exit"
        if not status.exists() or status.read_text().strip() != "0":
            cases.append({"case":case,"exit":int(status.read_text()) if status.exists() else None,
                          "completed":False})
            continue
        paths = [root/"results"/f"case-{case}-rank-{rank:02d}.json" for rank in range(16)]
        raw = [p.read_bytes() for p in paths]
        rows = [json.loads(data) for data in raw]
        assert [row["rank"] for row in rows] == list(range(16))
        assert all(row["case"]==case and row["all_output_storage_bits_equal"] for row in rows)
        assert sum(row["actual_local_rows"]==0 for row in rows)==wanted_inactive
        runtime_fields = ("production_source_sha256","actual_owner_capacity","dispatch_capacities",
                          "binding_sha256","provider_sha256")
        info = {name:rows[0][name] for name in runtime_fields}
        assert all(row[name]==value for row in rows for name,value in info.items())
        assert all(len(row["host_samples_ms"][arm])==8 for row in rows for arm in versions)
        envelope = {arm:[max(row["host_samples_ms"][arm][index] for row in rows) for index in range(8)]
                    for arm in versions}
        meds = {arm:median(times) for arm,times in envelope.items()}
        changes = {arm:meds[arm]-meds["combined"] for arm in ("existing_first","existing_repeat")}
        cases.append({"case":case,"completed":True,"inactive_ranks":wanted_inactive,
                      "slowest_rank_host_median_ms":meds,"combined_host_savings_ms":changes,
                      "all_16_ranks_storage_equal":True,
                      "rank_receipts_sha256":[sha256(data).hexdigest() for data in raw],**info})
    return {"scope":"Existing, combined, existing (fresh sequence) of warmed dispatch on one EP16 group. "
                     "Nonuniform synthetic weights/routes. Actual capacity collective, host readback and dispatch included.",
            "cases":cases}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(summarize(p.parse_args().root),indent=2,allow_nan=False))
