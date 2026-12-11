"""Compare replica-only replay with the same and reduced receive ceilings."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ARMS = ("common", "replica_common", "replica_tight")


def audit(root):
    if (root / "probe.exit").read_text().strip() != "0":
        raise ValueError("Expected a terminal successful device probe")
    layers = {}
    hashes = {}
    for layer in (0, 9, 19):
        plan_bytes = (root / f"layer-{layer:02d}-replica-plan.json").read_bytes()
        plan = json.loads(plan_bytes)
        rows = []
        for rank in range(16):
            source = root / "results" / f"layer-{layer:02d}-rank-{rank:02d}.json"
            raw = source.read_bytes()
            r = json.loads(raw)
            if (not r["output_bitwise_match"] or not r["observed_counts_match"] or
                    (r["layer"], r["rank"], r["received_count"], r["balanced_received_count"], r["fixture_sha256"])
                    != (layer, rank, plan["before"][rank], plan["after"][rank], plan["fixture_sha256"])):
                raise ValueError(f"Unexpected device result: {source.name}")
            hashes[source.name] = sha256(raw).hexdigest()
            rows.append(r)
        summary = {}
        for arm in ARMS:
            timing = [r["device_ms"][arm] for r in rows]
            memory = [r["allocated_peak_growth_bytes"][arm] for r in rows]
            if not all(len(x) == 4 for x in timing + memory):
                raise ValueError(f"Missing device repeats on arm {arm}")
            limit = max(plan["after"] if arm == "replica_tight" else plan["before"])
            if any(r["limits"][arm] != limit for r in rows):
                raise ValueError(f"Incorrect receive limit on arm {arm}")
            worst = [max(x) for x in zip(*timing)]
            summary[arm] = {"receive_limit": limit, "slowest_rank_ms": worst,
                            "median_slowest_rank_ms": median(worst),
                            "peak_rank_workspace_growth_bytes": max(max(x) for x in memory)}
        layers[layer] = {"plan_sha256": sha256(plan_bytes).hexdigest(), "moved_edges": plan["moved_edges"],
                         "bitwise_and_counts_validated_ranks": 16, "arms": summary}
    return {"scope": "The same EP16 provider, same logical Top-6 and scores, and the same synthetic expert bank. "
                     "Measured sender histograms are replayed with synthesized token order and hidden values.",
            "layers": layers, "rank_receipt_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
