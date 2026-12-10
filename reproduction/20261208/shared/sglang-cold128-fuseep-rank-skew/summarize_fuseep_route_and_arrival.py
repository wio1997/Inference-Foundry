"""Recompute the balanced, observed-routing and delayed replay windows."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


SCENARIOS = ("balanced", "recorded_routes", "recorded_routes_and_arrivals")
PLACEMENT_SCENARIOS = ("recorded_routes", "deepinfer_local_swaps")
RANKS = 16
WINDOWS = 12


def summarize(job):
    assert (job / "run.exit").read_text().strip() == "0"
    result = {}
    for file in sorted(job.glob("*-fixture.json")):
        label = file.name.removesuffix("-fixture.json")
        raw = file.read_bytes()
        pin = sha256(raw).hexdigest()
        fixture = json.loads(raw)
        directory = job / "results" / label
        receipts = [json.loads((directory / f"rank-{rank:02}.json").read_bytes()) for rank in range(RANKS)]
        for rank, sample in enumerate(receipts):
            assert sample["rank"] == rank and sample["fixture_sha256"] == pin
            for key in ("source_rows", "active_rows"):
                assert sample[key] == fixture["ranks"][rank][key]
        capacities = {row["capacity"] for row in receipts}
        assert len(capacities) == 1
        stats = {}
        scenarios = PLACEMENT_SCENARIOS if "logical_placement_after" in fixture else SCENARIOS
        for scenario in scenarios:
            arms = [sample["arms"][scenario] for sample in receipts]
            assert all(len(arm) == WINDOWS for arm in arms)
            summaries = []
            for split in zip(*arms):
                stamps = [row["launch_ns"] for row in split]
                times = [row["stream_ms"] for row in split]
                assert all(isfinite(value) and value > 0 for value in times)
                summaries.append({"host_arrival_ms": (max(stamps) - min(stamps)) / 1e6,
                                  "max_rank_stream_ms": max(times)})
            stats[scenario] = {f"median_{key}": median(window[key] for window in summaries)
                               for key in summaries[0]}
            stats[scenario]["windows"] = summaries
        result[label] = {"ordinal": fixture["ordinal"], "layer": fixture["layer"], "fixture_sha256": pin,
                         "capacity": capacities.pop(), "scenarios": stats}
    if not result:
        raise ValueError("No device replay receipt")
    return {"scope": "Matched sender geometry. Synthetic weights and route ordering. Delays are verified by actual host launch timestamps.",
            "windows_per_scenario_and_rank": WINDOWS, "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.job.resolve(strict=True)), indent=2, allow_nan=False))
