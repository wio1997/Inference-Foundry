"""Recompute the matched synthetic EP16 dispatch timings from rank receipts."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


ROWS = (32, 20, 5)
RANKS = 16
WINDOWS = 12
ARMS = ("incumbent", "compact")


def summarize(raw):
    packed = json.loads(raw)
    assert len(packed) == RANKS
    ranks = []
    for rank in range(RANKS):
        receipt = json.loads(b64decode(packed[f"rank-{rank:02}.json"], validate=True))
        assert receipt["rank"] == rank
        assert tuple(x["rows"] for x in receipt["cases"]) == ROWS
        ranks.append(receipt["cases"])

    cases = []
    for index, rows in enumerate(ROWS):
        data = [result[index] for result in ranks]
        case = {"rows_per_sender": rows,
                "paired_max_absolute_error": max(r["paired_max_absolute_error"] for r in data)}
        window_maxima = {}
        for arm in ARMS:
            samples = [r["timings"][arm]["samples_ms"] for r in data]
            assert all(len(block) == WINDOWS for block in samples)
            assert all(isfinite(value) and value > 0 for block in samples for value in block)
            rank_medians = [median(block) for block in samples]
            critical_rank = [max(window) for window in zip(*samples, strict=True)]
            window_maxima[arm] = critical_rank
            case[arm] = {
                "median_rank_stream_ms": median(rank_medians),
                "median_of_window_max_rank_stream_ms": median(critical_rank),
                "min_of_window_max_rank_stream_ms": min(critical_rank),
                "max_of_window_max_rank_stream_ms": max(critical_rank),
            }
        incumbent, compact = (window_maxima[arm] for arm in ARMS)
        differences = [after - before for before, after in zip(incumbent, compact, strict=True)]
        case["compact_slower_windows"] = sum(value > 0 for value in differences)
        case["median_paired_delta_ms"] = median(differences)
        cases.append(case)
    return {"scope": "Same-host synthetic EP16 event timing, alternating arm order. No service workload.",
            "windows_per_arm_and_rank": WINDOWS, "raw_rank_receipts_sha256": sha256(raw).hexdigest(), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.receipt.read_bytes()), indent=2))
