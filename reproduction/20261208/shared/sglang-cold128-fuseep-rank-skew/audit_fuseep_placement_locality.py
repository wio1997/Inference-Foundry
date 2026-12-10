"""Replay observed source histograms under the selected expert placements."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from evaluate_deepinfer_expert_placement import PLACEMENT_SHA256, RANKS, SLOTS
from prepare_fuseep_placement_replay import preserve_replica_histograms, projected_histograms


def summarize(histograms):
    matrix = [[0] * RANKS for _ in range(RANKS)]
    for sender, hist in enumerate(histograms):
        for slot, count in hist:
            matrix[sender][slot // SLOTS] += count
    total = sum(map(sum, matrix))
    assert total == 196608
    received = [sum(row[j] for row in matrix) for j in range(RANKS)]
    return {"max_receiver": max(received), "max_receiver_to_mean": max(received) / (total / RANKS),
            "same_rank_routes": sum(row[i] for i, row in enumerate(matrix)),
            "cross_attention_dp_routes": sum(n for i, row in enumerate(matrix) for j, n in enumerate(row) if i // 4 != j // 4),
            "largest_sender_receiver_pair": max(max(row) for row in matrix)}


def audit(source, before, broad, limited):
    original, wide, reduced = (json.loads(file.read_bytes())["physical_to_logical_map"] for file in (before, broad, limited))
    assert sha256(before.read_bytes()).hexdigest() == PLACEMENT_SHA256
    by_key = defaultdict(dict)
    hashes = {}
    for file in sorted(source.glob("rank-??.jsonl")):
        raw = file.read_bytes()
        hashes[file.name] = sha256(raw).hexdigest()
        for entry in map(json.loads, raw.splitlines()):
            if entry["source_rows"] != 2048 or entry["active_rows"] != 2048:
                continue
            key = entry["layer"], entry["ordinal"]
            rank = entry["rank"]
            assert rank not in by_key[key]
            by_key[key][rank] = entry["sent_by_expert"]
    cases = {}
    for (layer, ordinal), rows in sorted(by_key.items()):
        assert set(rows) == set(range(RANKS))
        expected, target, candidate = original[layer], wide[layer], reduced[layer]
        count = Counter(expected)
        assert count == Counter(candidate)
        assert all(a == b for a, b in zip(expected, candidate) if count[a] > 1)
        ranks = [{"histogram": rows[r]} for r in range(RANKS)]
        variants = {"observed_control": [r["histogram"] for r in ranks],
                    "broad_even_replica_projection": projected_histograms(ranks, expected, target),
                    "limited_same_replica_projection": preserve_replica_histograms(ranks, expected, candidate)}
        cases.setdefault(str(layer), []).append({"ordinal": ordinal, **{label: summarize(hist) for label, hist in variants.items()}})
    if not cases:
        raise ValueError("No complete large-Prefill sender traffic samples")
    summary = {layer: {label: {metric: mean(row[label][metric] for row in windows) for metric in windows[0][label]}
                       for label in windows[0] if label != "ordinal"} for layer, windows in cases.items()}
    return {"source_rank_sha256": hashes, "incumbent_placement_sha256": PLACEMENT_SHA256,
            "broad_placement_sha256": sha256(broad.read_bytes()).hexdigest(),
            "limited_placement_sha256": sha256(limited.read_bytes()).hexdigest(),
            "cases": cases, "per_layer_means": summary,
            "scope": "Source logical traffic is held fixed. The wide projection evenly splits replicas; the limited projection preserves actual replica identity. These are route-count estimates, not HCCL bandwidth or performance."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "before", "broad", "limited"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(*(path.resolve(strict=True) for path in vars(args).values())), indent=2, allow_nan=False))
