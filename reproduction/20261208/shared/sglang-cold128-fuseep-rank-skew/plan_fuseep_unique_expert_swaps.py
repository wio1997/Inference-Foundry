"""Rank-preserving replica layout with bounded moves of unreplicated experts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluate_deepinfer_expert_placement import (
    PLACEMENT_SHA256, POLICY_COMMIT, expected_peaks, local_swaps, logical_load, objective,
)


def plan(base_path, sample_path):
    raw = base_path.read_bytes()
    baseline_digest = sha256(raw).hexdigest()
    assert baseline_digest == PLACEMENT_SHA256
    original = json.loads(raw)["physical_to_logical_map"]
    assert len(original) == 40
    sample_bytes = sample_path.read_bytes()
    by_layer = defaultdict(list)
    for row in json.loads(sample_bytes)["samples"]:
        layer = row["layer"]
        if 0 <= layer < 20 and sum(row["per_expert_receives"]):
            logical = logical_load(original[layer], row["per_expert_receives"])
            by_layer[layer].append((row, logical))

    candidate = list(original)
    summary = {}
    for layer, rows in sorted(by_layer.items()):
        rows.sort(key=lambda entry: entry[0]["ordinal"])
        if len(rows) < 4:
            continue
        train, check = rows[::2], rows[1::2]
        before = original[layer]
        after = local_swaps(before, train, unique_only=True)
        multiplicity = Counter(before)
        assert all(a == b for a, b in zip(before, after) if multiplicity[a] > 1)
        assert Counter(after) == multiplicity
        old_peaks, new_peaks = (expected_peaks(layout, check) for layout in (before, after))
        old_score, new_score = map(objective, (old_peaks, new_peaks))
        selected = "unique_only_swaps" if new_score < old_score else "incumbent"
        if selected != "incumbent":
            candidate[layer] = after
        changed = sum(a != b for a, b in zip(before, candidate[layer]))
        assert changed <= 8
        summary[str(layer)] = {"selected": selected, "changed_slots": changed,
                               "held_out": {"incumbent": old_peaks, "unique_only_swaps": new_peaks},
                               "held_out_score": {"incumbent": old_score, "unique_only_swaps": new_score}}
    if not summary:
        raise ValueError("No layer with a fit and held-out windows")
    return {"physical_to_logical_map": candidate}, {
        "policy_commit": POLICY_COMMIT, "initial_placement_sha256": baseline_digest,
        "skew_summary_sha256": sha256(sample_bytes).hexdigest(), "layers": summary,
        "scope": "Local adaptation of the DeepInfer peak objective. Only unreplicated experts move. All existing replicas keep the exact physical slots. Held-out expected receive loads are estimates."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("placement", "samples", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    candidate, summary = plan(args.placement, args.samples)
    raw = (json.dumps(candidate, separators=(",", ":")) + "\n").encode()
    args.output.write_bytes(raw)
    summary["candidate_placement_sha256"] = sha256(raw).hexdigest()
    print(json.dumps(summary, indent=2, allow_nan=False))
