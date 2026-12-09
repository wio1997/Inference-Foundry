"""Validate all completed EP16 worker receipts independently of TorchElastic."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def read(ep):
    files = sorted((ep / "rank-results").glob("rank-*.json"))
    rows = [json.loads(file.read_text()) for file in files]
    if [row["rank"] for row in rows] != list(range(16)):
        raise ValueError("Expected all sixteen EP16 rank receipts")
    if not all(row["invalid_route_rejected"] for row in rows):
        raise ValueError("The invalid route control did not pass")
    summary = []
    for index, name in enumerate(("uniform", "skew", "empty_source_rank")):
        cases = [row["cases"][index] for row in rows]
        expected = ([0] + [2048] * 15) if name == "empty_source_rank" else [2048] * 16
        if {c["distribution"] for c in cases} != {name} or [c["local_rows"] for c in cases] != expected:
            raise ValueError(f"Rank input geometry differs in {name}")
        capacities = {case["identical_capacity"] for case in cases}
        if len(capacities) != 1:
            raise ValueError(f"Ranks disagree on the verified capacity in {name}")
        timing = {}
        for arm in ("legacy", "direct"):
            values = [case["capacity_probe_median_ms"][arm] for case in cases]
            if not all(0 < v < float("inf") for v in values):
                raise ValueError(f"Invalid timing data in {name}")
            timing[arm] = {"median_rank_ms": median(values), "slowest_rank_median_ms": max(values)}
        summary.append({"case": name, "identical_capacity": capacities.pop(), "timing": timing})
    return summary, {file.name: sha256(file.read_bytes()).hexdigest() for file in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ep", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("digests", type=Path)
    args = parser.parse_args()
    metrics, digests = read(args.ep)
    for path, value in ((args.receipt, metrics), (args.digests, digests)):
        with path.open("x") as output:
            json.dump(value, output, indent=2)
            output.write("\n")
