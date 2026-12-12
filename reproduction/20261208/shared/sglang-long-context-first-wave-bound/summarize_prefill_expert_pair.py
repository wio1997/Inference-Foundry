"""Summarize EP16 numerics and matched slowest-rank device timings."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


def audit(directory, fixture):
    digest = sha256(fixture.read_bytes()).hexdigest()
    samples = []
    pins = {}
    for rank in range(16):
        path = directory / f"rank-{rank:02}.json"
        raw = path.read_bytes()
        row = json.loads(raw)
        assert row["rank"] == rank and row["source_rows"] == 2048
        assert row["fixture_sha256"] == digest and row["received_routes"] <= row["capacity"]
        assert len(row["stream_ms"]["legacy"]) == len(row["stream_ms"]["native"]) == 10
        assert all(isfinite(value) and value > 0 for arm in row["stream_ms"].values() for value in arm)
        samples.append(row)
        pins[path.name] = sha256(raw).hexdigest()
    results = {}
    rank_max_by_arm = {}
    for arm in ("legacy", "native"):
        by_trial = list(zip(*(row["stream_ms"][arm] for row in samples)))
        rank_max = [max(times) for times in by_trial]
        rank_max_by_arm[arm] = rank_max
        results[arm] = {"median_slowest_rank_ms": median(rank_max), "slowest_rank_ms_by_sample": rank_max}
    checks = [row["check"] for row in samples]
    return {
        "scope": "One nominal 2,048-row physical EP16 route histogram from a cold 128K prefill step. Both call paths use the same synthetic tensors.",
        "fixture_sha256": digest, "source_ranks": len(samples), "nominal_rows_per_rank": 2048,
        "rank_receipt_sha256": pins,
        "numerics": {"all_expert_counts_exact": all(x["reference_counts_exact"] and x["native_counts_exact"] for x in checks),
                     "max_absolute_error": max(x["max_absolute_error"] for x in checks),
                     "values_outside_tolerance": sum(x["values_outside_tolerance"] for x in checks),
                     "tolerance": samples[0]["tolerance"]},
        "device_stream": results,
        "paired_median_slowest_rank_ms_native_minus_legacy": median(
            right - left for left, right in zip(rank_max_by_arm["legacy"], rank_max_by_arm["native"])
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("fixture", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
