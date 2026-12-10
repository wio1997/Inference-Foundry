"""Build an EP16 placement comparison with the same logical routes per sender."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluate_deepinfer_expert_placement import (
    PHYSICAL, PLACEMENT_SHA256, RANKS, SLOTS, expected_peaks, local_swaps, logical_load, objective,
)


def projected_histograms(ranks, before, after):
    copies = defaultdict(list)
    for physical, expert in enumerate(after):
        copies[expert].append(physical)
    indices = Counter()
    result = []
    for row in ranks:
        loads = logical_load(before, physical_vector(row["histogram"]))
        sent = Counter()
        for expert, count in enumerate(loads):
            if not count:
                continue
            slots = copies[expert]
            blocks, remainder = divmod(count, len(slots))
            for offset in range(len(slots)):
                moved = blocks + (offset < remainder)
                if moved:
                    sent[slots[(indices[expert] + offset) % len(slots)]] += moved
            indices[expert] += remainder
        assert logical_load(after, physical_vector(sent.items())) == loads
        result.append(sorted(sent.items()))
    return result


def physical_vector(histogram):
    counts = [0] * PHYSICAL
    for expert, count in histogram:
        assert 0 <= expert < PHYSICAL and count > 0 and counts[expert] == 0
        counts[expert] = count
    return counts


def owners(histograms):
    totals = [0] * RANKS
    for histogram in histograms:
        for physical, count in histogram:
            totals[physical // SLOTS] += count
    return totals


def prepare(base_path, samples_path, before_path, output_path, max_swaps):
    base = base_path.read_bytes()
    assert sha256(base).hexdigest() == PLACEMENT_SHA256
    samples_raw, before_raw = samples_path.read_bytes(), before_path.read_bytes()
    samples, replay = json.loads(samples_raw), json.loads(before_raw)
    layer = replay["layer"]
    layouts = json.loads(base)["physical_to_logical_map"]
    before = layouts[layer]
    counts = [(row, logical_load(before, row["per_expert_receives"])) for row in samples["samples"]
              if row["layer"] == layer and sum(row["per_expert_receives"])]
    after = local_swaps(before, counts, max_swaps)
    if before == after:
        raise ValueError("Calibration rows yield no improving swaps")
    assert objective(expected_peaks(after, counts)) < objective(expected_peaks(before, counts))
    new_histograms = projected_histograms(replay["ranks"], before, after)
    old_peaks = owners(row["histogram"] for row in replay["ranks"])
    new_peaks = owners(new_histograms)
    for rank, row in enumerate(replay["ranks"]):
        row["candidate_histogram"] = new_histograms[rank]
    replay["logical_placement_before"] = before
    replay["logical_placement_after"] = after
    replay["fit_details"] = {"known_calibration_ordinals": [row["ordinal"] for row, _ in counts],
                             "baseline_peak_to_mean_fit": objective(expected_peaks(before, counts)),
                             "candidate_peak_to_mean_fit": objective(expected_peaks(after, counts)),
                             "observed_reference_receives": old_peaks, "candidate_receives": new_peaks,
                             "slots_changed": sum(a != b for a, b in zip(before, after)),
                             "source_sample_sha256": sha256(samples_raw).hexdigest(),
                             "replay_fixture_sha256": sha256(before_raw).hexdigest(),
                             "scope": "Fit to recorded samples, including the replayed sample. This is a causal device fixture, not an unseen-input or serving estimate."}
    output_path.write_text(json.dumps(replay, separators=(",", ":")) + "\n")
    print(json.dumps(replay["fit_details"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("placement", "samples", "fixture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-swaps", type=int, default=8)
    args = parser.parse_args()
    prepare(args.placement, args.samples, args.fixture, args.output, args.max_swaps)
