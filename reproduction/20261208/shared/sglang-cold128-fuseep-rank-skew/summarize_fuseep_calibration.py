"""Reconcile the 20-layer count-only diagnostic for offline expert placement."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


EP = 16
SLOTS = 25
LAYERS = 20
PREFILL = (8192, 8192, 8192, 8192)


def summarize(source):
    groups = defaultdict(dict)
    hashes = {}
    for rank in range(EP):
        file = source / f"rank-{rank:02}.jsonl"
        data = file.read_bytes()
        hashes[file.name] = sha256(data).hexdigest()
        for line in data.splitlines():
            row = json.loads(line)
            assert row["rank"] == rank and tuple(row["batch_tokens"]) == PREFILL
            assert 0 <= row["layer"] < LAYERS and row["source_rows"] == 2048
            assert len(row["received"]) == SLOTS and all(value >= 0 for value in row["received"])
            assert sum(row["received"]) <= row["capacity"]
            key = row["ordinal"], row["layer"]
            assert rank not in groups[key]
            groups[key][rank] = row
    samples, incomplete = [], []
    for (ordinal, layer), ranks in sorted(groups.items()):
        if set(ranks) != set(range(EP)):
            incomplete.append({"ordinal": ordinal, "layer": layer, "ranks": sorted(ranks)})
            continue
        per_rank = [ranks[i]["received"] for i in range(EP)]
        total = sum(sum(r) for r in per_rank)
        assert total == sum(PREFILL) * 6, (ordinal, layer, total)
        samples.append({"ordinal": ordinal, "layer": layer, "batch_tokens": PREFILL,
                        "per_expert_receives": [value for rank in per_rank for value in rank],
                        "rank_receives": [sum(values) for values in per_rank]})
    if not samples:
        raise ValueError("No complete four-DP calibration groups")
    counts = Counter(row["layer"] for row in samples)
    return {"scope": "Device-reported expert counts for cold 128K with all four DP groups in Prefill. No extra collective or input route recording.",
            "rank_receipt_sha256": hashes, "windows_per_layer": dict(sorted(counts.items())),
            "incomplete_cases": incomplete, "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.rank_receipts.resolve(strict=True)), indent=2, allow_nan=False))
