"""Summarize output equality, peak Torch increments and paired EP16 latency."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


def audit(directory, fixture):
    digest = sha256(fixture.read_bytes()).hexdigest()
    samples, pins = [], {}
    for rank in range(16):
        path = directory / f"rank-{rank:02}.json"
        raw = path.read_bytes()
        row = json.loads(raw)
        assert row["rank"] == rank and row["source_rows"] == 2048 and row["fixture_sha256"] == digest
        assert row["bounded_capacities"] == [98304, 49152] and row["received_routes"] <= row["exact_capacity"]
        assert set(row["arms"]) == {"exact", "two_waves", "four_waves"}
        for values in row["arms"].values():
            assert all(len(sample) == 9 for sample in values.values())
            assert all(isfinite(value) and value >= 0 for sample in values.values() for value in sample)
        samples.append(row)
        pins[path.name] = sha256(raw).hexdigest()
    exact, = {row["exact_capacity"] for row in samples}
    trials, results = {}, {}
    for name in ("exact", "two_waves", "four_waves"):
        arm = [row["arms"][name] for row in samples]
        walls = [max(trial) for trial in zip(*(row["synchronized_wall_ms"] for row in arm))]
        device_streams = [max(trial) for trial in zip(*(row["stream_ms"] for row in arm))]
        results[name] = {"median_slowest_rank_synchronized_wall_ms": median(walls),
                         "median_slowest_rank_stream_ms": median(device_streams),
                         "max_torch_peak_increment_mib": max(max(row["torch_peak_increment_bytes"]) for row in arm) / 2**20}
        trials[name] = walls
    for name in ("two_waves", "four_waves"):
        checks = [row["checks"][name] for row in samples]
        results[name].update(
            counts_exact=all(row["counts_exact"] for row in checks),
            max_absolute_error=max(row["max_absolute_error"] for row in checks),
            total_values_outside_tolerance=sum(row["outside_tolerance"] for row in checks),
            paired_median_wall_delta_ms=median(new - old for old, new in zip(trials["exact"], trials[name])),
        )
    return {
        "scope": "One measured EP16 route histogram reconstructed at 2,048 rows, with synthetic weights and activations. Peak memory measures Torch-tracked allocations in the isolated benchmark.",
        "fixture_sha256": digest, "rank_receipt_sha256": pins, "exact_received_capacity": exact,
        "tolerance": samples[0]["tolerance"], "arms": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
