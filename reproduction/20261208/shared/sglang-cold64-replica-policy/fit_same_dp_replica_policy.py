"""Select a guarded replica split from measured four-DP cold-64K sends."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
from statistics import median


SLOTS_PER_OWNER = 25
TILES_PER_SENDER = 12


def estimate(receive, sender_counts, source, first, second, first_bp, both_bp):
    """Upper bound on the worst receive count with unknown token ordering within tiles."""
    first_high = sum(n * first_bp // 10000 for n in sender_counts)
    first_low = sum(max(0, n * first_bp // 10000 - (TILES_PER_SENDER - 1)) for n in sender_counts)
    all_low = sum(max(0, n * both_bp // 10000 - (TILES_PER_SENDER - 1)) for n in sender_counts)
    all_high = sum(n * both_bp // 10000 for n in sender_counts)
    updated = receive.copy()
    updated[source] -= all_low
    updated[first] += first_high
    updated[second] += all_high - first_low
    return max(receive) - max(updated)


def fit_layer(samples, placement, layer):
    training, holdout = samples[::2], samples[1::2]
    if len(training) < 2 or len(holdout) < 2:
        return None
    options = defaultdict(list)
    for slot, logical in enumerate(placement):
        options[logical, slot // 100].append(slot)
    best = None
    for replicas in options.values():
        for source in replicas:
            for first in replicas:
                for second in replicas:
                    ranks = [slot // SLOTS_PER_OWNER for slot in (source, first, second)]
                    if len(set(ranks)) != 3:
                        continue
                    for first_bp in range(1000, 6001, 500):
                        for both_bp in range(first_bp + 1000, 10001, 500):
                            values = [estimate(receive, [s[source] for s in sends], *ranks, first_bp, both_bp)
                                      for _, receive, sends in training]
                            if min(values) < 0 or median(values) <= 0:
                                continue
                            score = (median(values), min(values), -both_bp)
                            if best is None or score > best[0]:
                                best = (score, source, first, second, first_bp, both_bp, values)
    if best is None:
        return None
    _, source, first, second, first_bp, both_bp, training_values = best
    ranks = [slot // SLOTS_PER_OWNER for slot in (source, first, second)]
    values = [estimate(receive, [s[source] for s in sends], *ranks, first_bp, both_bp)
              for _, receive, sends in holdout]
    return {"layer": layer, "source_slot": source, "first_slot": first, "second_slot": second,
            "source_rank_basis_points": [[first_bp, both_bp] for _ in range(16)],
            "train_ordinals": [ordinal for ordinal, _, _ in training], "training_worst_receive_reduction": training_values,
            "holdout_ordinals": [ordinal for ordinal, _, _ in holdout], "holdout_worst_receive_reduction": values,
            "eligible_for_probe": min(values) >= 0 and median(values) > 0}


def fit(job):
    if (job / "audit.exit").read_text().strip() != "0":
        raise ValueError("The source capture requires completed send/receive cross-validation")
    audit = json.loads((job / "replica-source-audit.json").read_bytes())
    control = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    control.relative_to(job)
    command = shlex.split(shlex.split((control / "launch.sh").read_text())[-1])
    placement_path = Path(command[command.index("--init-expert-location") + 1]).relative_to("/task")
    placement = (control / "runtime" / placement_path).read_bytes()
    placement_sha = sha256(placement).hexdigest()
    if placement_sha != audit["placement_sha256"]:
        raise ValueError("Expected the exact measured placement")
    layers = json.loads(placement)["physical_to_logical_map"]
    complete = {(row["ordinal"], row["layer"]) for row in audit["complete"]}
    records = defaultdict(dict)
    for rank in range(16):
        filename = f"rank-{rank:02}.jsonl"
        raw = (control / "runtime/fuseep-rank-skew" / filename).read_bytes()
        if sha256(raw).hexdigest() != audit["source_rank_sha256"][filename]:
            raise ValueError("Capture changed after validation")
        for line in raw.splitlines():
            row = json.loads(line)
            key = row["ordinal"], row["layer"]
            if key in complete:
                records[key][rank] = row
    grouped = defaultdict(list)
    for (ordinal, layer), rows in sorted(records.items()):
        grouped[layer].append((ordinal, [sum(rows[r]["received"]) for r in range(16)],
                               [Counter(dict(rows[r]["sent_by_expert"])) for r in range(16)]))
    proposals = [rule for layer, samples in sorted(grouped.items())
                 if (rule := fit_layer(samples, layers[layer], layer)) is not None]
    return {"scope": "An offline cold-64K calibration. The conservative bound allows rounding in all 12 device tiles "
                     "per sender. Actual device time and end-to-end performance require a separate probe.",
            "placement_sha256": placement_sha, "rules": [row for row in proposals if row["eligible_for_probe"]],
            "rejected": [row for row in proposals if not row["eligible_for_probe"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(fit(parser.parse_args().job), indent=2, allow_nan=False))
