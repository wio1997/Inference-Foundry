"""Classify the measured replica placements at one fixed provider receive bound."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ARMS = ("common", "cross_dp", "within_dp_single", "within_dp_split")


def audit(root):
    if (root / "probe.exit").read_text().strip() != "0":
        raise ValueError("GPU work has not finished successfully")
    by_arm = {}
    ranks = []
    hashes = {}
    for rank in range(16):
        path = root / "results" / f"layer-09-rank-{rank:02d}.json"
        raw = path.read_bytes()
        d = json.loads(raw)
        if (d["rank"] != rank or d["layer"] != 9 or not d["output_bitwise_match"] or
                not d["observed_counts_match"] or set(d["limits"].values()) != {17449}):
            raise ValueError(f"Unexpected same-bound result {path.name}")
        ranks.append(d)
        hashes[path.name] = sha256(raw).hexdigest()
    for arm in ARMS:
        rows = [d["device_ms"][arm] for d in ranks]
        memory = [d["allocated_peak_growth_bytes"][arm] for d in ranks]
        worst = [max(values) for values in zip(*rows)]
        if len(worst) != 4:
            raise ValueError("Expected four ordered same-bound trials")
        by_arm[arm] = {"device_window_max_ms": worst, "median_device_window_max_ms": median(worst),
                       "rank_working_set_peak_bytes": max(max(values) for values in memory),
                       "receive_counts": [d["received_count"] if arm == "common" else d["replica_received"][arm]
                                          for d in ranks]}
    if {max(by_arm[arm]["receive_counts"]) for arm in ARMS[1:]} != {14305}:
        raise ValueError("Replica plans have different global receives")
    return {"scope": "One measured sender histogram. Common and all replica arms keep the same provider cap, "
                     "weights, logical Top-6 and per-route scores. Replica arms move equal route counts.",
            "ranks_bitwise_and_counts_match": 16, "fixture_sha256": ranks[0]["fixture_sha256"],
            "provider_receive_bound": 17449, "arms": by_arm, "rank_receipt_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
