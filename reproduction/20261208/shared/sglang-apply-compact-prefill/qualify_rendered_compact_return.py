"""Validate the actual compact shard on TP4 and reduce its timing samples."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def qualify(probe):
    assert (probe / "pipeline.exit").read_text().strip() == "0"
    source = sha256((probe / "deployed_smla_query_parallel.py").read_bytes()).hexdigest()
    paths = [probe / f"rank-{rank}.json" for rank in range(4)]
    raw = [p.read_bytes() for p in paths]
    records = [json.loads(data) for data in raw]
    assert [r["rank"] for r in records] == list(range(4))
    counts = {len(a) for r in records for a in r["timing"].values()}
    trials, = counts
    assert trials >= 1
    for rank in records:
        assert rank["ratio"] == 2 and rank["endpoint"] == 65536
        assert rank["shard_sha256"] == source and rank["after_stream_change"] and rank["after_scratch_growth"]
        assert rank["compact_only_scratch_bytes"] == 96 * 2**20
        assert rank["expanded_mixed_scratch_bytes"] == 384 * 2**20
        assert len(rank["parity"]) == 2 and all(check["bitwise_equal"] and check["max_abs_error"] == 0
                                                  for check in rank["parity"])
        assert rank["checkpoint_index_sha256"] == records[0]["checkpoint_index_sha256"]

    def compare(metric):
        full, compact = ([max(record["timing"][arm][i][metric] for record in records) for i in range(trials)]
                         for arm in ("full", "compact"))
        differences = [before - after for before, after in zip(full, compact)]
        return {"full_median": median(full), "compact_median": median(compact),
                "paired_saved_median": median(differences),
                "compact_faster_trials": sum(x > 0 for x in differences), "trials": trials}

    return {
        "scope": "Actual rendered TP4 shard, real rank-local layer-19 WO_A and WQ_B with fixed synthetic Q/KV.",
        "ratio": 2, "prefix_end": 65536, "bitwise_checks": sum(len(row["parity"]) for row in records),
        "checked_rank_source_sha256": source,
        "rank_receipts_sha256": [sha256(data).hexdigest() for data in raw],
        "device_ms": compare("device_ms"),
        "synchronized_host_ms": compare("synchronized_host_ms"),
        "compact_only_scratch_mib": 96, "mixed_scratch_mib": 384,
        "checks_after_stream_change_and_scratch_growth": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    print(json.dumps(qualify(parser.parse_args().probe), indent=2, allow_nan=False))
