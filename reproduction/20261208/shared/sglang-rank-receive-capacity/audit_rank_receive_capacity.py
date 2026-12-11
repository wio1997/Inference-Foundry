"""Aggregate the per-rank geometry, event timings and actual allocation peaks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def audit(root):
    if (root / "probe.exit").read_text().strip() != "0":
        raise ValueError("Device probe must finish successfully")
    result = {}
    sources = {}
    for layer in (0, 9, 19):
        cohort = []
        for rank in range(16):
            name = f"layer-{layer:02d}-rank-{rank:02d}.json"
            raw = (root / "results" / name).read_bytes()
            row = json.loads(raw)
            if ((row["layer"], row["rank"]) != (layer, rank) or not row["observed_counts_match"]
                    or not row["output_bitwise_match"] or row["limits"]["local"] != row["received_count"]):
                raise ValueError(f"Incorrect rank result: {name}")
            sources[name] = sha256(raw).hexdigest()
            cohort.append(row)
        if {r["limits"]["common"] for r in cohort} != {max(r["received_count"] for r in cohort)}:
            raise ValueError("Common ceiling does not match the worst owner")
        if len({r["fixture_sha256"] for r in cohort}) != 1:
            raise ValueError("All ranks must replay the same route fixture")
        summary = {}
        for mode in ("common", "local"):
            timings = [row["device_ms"][mode] for row in cohort]
            memory = [row["allocated_peak_growth_bytes"][mode] for row in cohort]
            if any(len(values) != 4 for values in timings + memory):
                raise ValueError("Expected four paired device trials per arm")
            critical = [max(values) for values in zip(*timings)]
            summary[mode] = {"max_rank_event_ms": critical, "median_max_rank_event_ms": median(critical),
                             "median_rank_peak_growth_bytes": median(max(x) for x in memory),
                             "max_rank_peak_growth_bytes": max(max(x) for x in memory)}
        result[layer] = {"fixture_sha256": cohort[0]["fixture_sha256"],
                         "rank_received_counts": [row["received_count"] for row in cohort],
                         "modes": summary,
                         "peak_saving_ranks": sum(max(r["allocated_peak_growth_bytes"]["local"])
                                                  < max(r["allocated_peak_growth_bytes"]["common"]) for r in cohort),
                         "ranks_bitwise_and_counts_match": 16}
    return {"scope": "Same 16-rank CANN 9.2 binding. Send histograms are measured; token order and hidden values "
                     "are synthesized. Device time uses the slowest rank per trial. Memory reports Torch allocator peaks.",
            "layers": result, "rank_receipt_sha256": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
