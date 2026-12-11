"""Evaluate layout crossover using the real production TP exchange cost."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(layout, paired):
    raw_layout = layout.read_bytes()
    raw_paired = paired.read_bytes()
    trial = json.loads(raw_layout)
    capture = json.loads(raw_paired)
    shapes = capture["device"]["active"]["cann_collectives"]["export_series"]
    records = [row for row in shapes if (row["op"], row["rank_size"], row["dtype"], row["element_count"])
               == ("alltoall", 4, "BFP16", 16777216)]
    assert sum(row["events"] for row in records) == 36
    pair_elapsed_ms = sum(row["union_ms"] for row in records) / 18
    packing_ms = sum(trial["packing_median_ms"].values())
    cases, plans = [], []
    for row in trial["cases"]:
        assert len(row["layout_checks"]) == 4 and all(x["bitwise_equal"] for x in row["layout_checks"])
        plans.extend([row["direct_metadata_comparison"], *[x["metadata_comparison"] for x in row["layout_checks"]]])
        direct = median(row["direct_kernel_ms"])
        slowest_shard = max(map(median, row["shard_kernel_ms"]))
        estimate = slowest_shard + packing_ms + pair_elapsed_ms
        cases.append({"prefix_end": row["end"], "ratio": row["ratio"], "direct_kernel_ms": direct,
                      "slowest_shard_kernel_ms": slowest_shard,
                      "sharded_with_estimated_exchange_ms": estimate, "estimated_sharding_margin_ms": direct - estimate,
                      "full_metadata_ms": median(row["direct_metadata_ms"]),
                      "shard_metadata_ms": median(value for batch in row["sharded_metadata_ms"] for value in batch)})
    assert len(plans) == 50 and all(row["retained_plan_unchanged_after_use"] and row["output_bitwise_equal_to_fresh_plan"]
                                    for row in plans)
    return {
        "scope": "Single-device exact geometry plus observed A2A timing from one production-layout step. The additive crossover estimate does not measure full TP or end-to-end latency.",
        "layout_sha256": sha256(raw_layout).hexdigest(), "paired_sha256": sha256(raw_paired).hexdigest(),
        "measured_a2a_count": 36, "estimated_two_exchanges_per_layer_ms": pair_elapsed_ms,
        "two_transposes_median_total_ms": packing_ms, "native_plan_checks": len(plans),
        "raw_plan_comparison": sorted({(p["changed_metadata_words"], p["first_changed_word"], p["last_changed_word"]) for p in plans}),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("paired", type=Path)
    print(json.dumps(summarize(**vars(parser.parse_args())), indent=2, allow_nan=False))
