"""Evaluate the pinned DeepInfer EPLB policy before reloading SGLang experts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from statistics import mean


RANKS = 16
SLOTS = 25
LOGICAL = 384
PHYSICAL = RANKS * SLOTS
POLICY_SHA256 = "52241603827a1a1d19a395d48f5d618a7336fd1ceee631127e6782c644f736dc"
POLICY_COMMIT = "7c67f0617044ff416e63db73fe772e818a552a90"
PLACEMENT_SHA256 = "7411c5d7143c5103b8b4a6b53f43abb225701e9abc9b2c5f8ec5b9e5ff7e41fe"


def logical_load(physical_layout, physical_counts):
    assert len(physical_layout) == len(physical_counts) == PHYSICAL
    loads = [0] * LOGICAL
    for expert, count in zip(physical_layout, physical_counts):
        assert 0 <= expert < LOGICAL and count >= 0
        loads[expert] += count
    assert sum(loads) == sum(physical_counts)
    return loads


def expected_receiver_load(layout, loads):
    copies = Counter(layout)
    assert set(copies) == set(range(LOGICAL))
    results = [
        sum(loads[expert] / copies[expert] for expert in layout[first:first + SLOTS])
        for first in range(0, PHYSICAL, SLOTS)
    ]
    assert abs(sum(results) - sum(loads)) < 1e-6
    return results


def expected_peaks(layout, batches):
    return [
        {"ordinal": case["ordinal"], "batch_tokens": case["batch_tokens"],
         "expected": max(expected_receiver_load(layout, counts)),
         "observed_reference": max(case["rank_receives"]),
         "mean": sum(counts) / RANKS}
        for case, counts in batches
    ]


def objective(peaks):
    normalized = [row["expected"] / row["mean"] for row in peaks]
    return max(normalized), mean(normalized)


def keep_resident_slots(original, candidate):
    ranked = []
    for first in range(0, PHYSICAL, SLOTS):
        before = original[first:first + SLOTS]
        after = Counter(candidate[first:first + SLOTS])
        retained = []
        for expert in before:
            if after[expert]:
                retained.append(expert)
                after[expert] -= 1
            else:
                retained.append(None)
        pending = iter(sorted(after.elements()))
        placed = [expert if expert is not None else next(pending) for expert in retained]
        assert Counter(placed) == Counter(candidate[first:first + SLOTS])
        ranked.extend(placed)
    return ranked


def local_swaps(original, train, limit=4, *, unique_only=False):
    """Apply the multi-step peak-load objective without a whole-layout rewrite."""
    copies = Counter(original)
    normalized = []
    for _, logical in train:
        scale = RANKS / sum(logical)
        normalized.append([logical[e] * scale / copies[e] for e in range(LOGICAL)])
    layout = list(original)
    for _ in range(limit):
        rank_slots = [layout[first:first + SLOTS] for first in range(0, PHYSICAL, SLOTS)]
        rank_experts = [set(slots) for slots in rank_slots]
        loads = [[sum(weights[e] for e in slots) for slots in rank_slots] for weights in normalized]
        heavy = {rank for row in loads for rank in range(RANKS) if row[rank] == max(row)}
        peaks = [max(row) for row in loads]
        best = (max(peaks), mean(peaks))
        swap = None
        for left, right in combinations(range(RANKS), 2):
            if left not in heavy and right not in heavy:
                continue
            retained = [max(row[k] for k in range(RANKS) if k not in (left, right)) for row in loads]
            for i, a in enumerate(rank_slots[left]):
                if a in rank_experts[right] or (unique_only and copies[a] != 1):
                    continue
                for j, b in enumerate(rank_slots[right]):
                    if b in rank_experts[left] or (unique_only and copies[b] != 1):
                        continue
                    updated = []
                    for weights, row, floor in zip(normalized, loads, retained):
                        delta = weights[b] - weights[a]
                        updated.append(max(floor, row[left] + delta, row[right] - delta))
                    score = max(updated), mean(updated)
                    if score < best:
                        best, swap = score, (left * SLOTS + i, right * SLOTS + j)
        if swap is None:
            break
        left, right = swap
        layout[left], layout[right] = layout[right], layout[left]
    assert Counter(layout) == Counter(original)
    if unique_only:
        assert all(a == b for a, b in zip(original, layout) if copies[a] > 1)
    return layout


def choose_layer(original, batches, policy, torch):
    train, held_out = batches[::2], batches[1::2]
    assert train and held_out
    values = torch.tensor([[counts] for _, counts in train], dtype=torch.int32)
    original_t = torch.tensor([original], dtype=torch.int64)
    copies = torch.bincount(original_t.flatten(), minlength=LOGICAL).view(1, -1)
    fixed_replica = original_t.gather(-1, policy._batch_greedy_indices(values, original_t, copies, SLOTS))
    relocated, _, _ = policy.rebalance_experts_global(values, PHYSICAL, SLOTS)
    candidates = {
        "incumbent": original,
        "deepinfer_placement_only": keep_resident_slots(original, fixed_replica[0].tolist()),
        "deepinfer_placement_and_replicas": keep_resident_slots(original, relocated[0].tolist()),
        "deepinfer_local_swaps": local_swaps(original, train),
    }
    assert Counter(candidates["deepinfer_placement_only"]) == Counter(original)
    checks = {}
    for name, placement in candidates.items():
        assert len(placement) == PHYSICAL and set(placement) == set(range(LOGICAL))
        peaks = expected_peaks(placement, held_out)
        checks[name] = {"held_out": peaks, "held_out_score": objective(peaks),
                        "train_score": objective(expected_peaks(placement, train))}
    selected = min(candidates, key=lambda name: checks[name]["held_out_score"])
    return candidates[selected], {"selected": selected, "checks": checks,
                                  "changed_slots": sum(x != y for x, y in zip(original, candidates[selected]))}


def evaluate(placement, skew, policy_path):
    import torch

    assert sha256(policy_path.read_bytes()).hexdigest() == POLICY_SHA256
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("task18_deepinfer_eplb_policy", policy_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    initial = placement.read_bytes()
    assert sha256(initial).hexdigest() == PLACEMENT_SHA256
    layouts = json.loads(initial)["physical_to_logical_map"]
    assert len(layouts) == 40
    accepted = skew.read_bytes()
    cases = defaultdict(list)
    for row in json.loads(accepted)["samples"]:
        if sum(row["per_expert_receives"]):
            ident = row["layer"]
            cases[ident].append((row, logical_load(layouts[ident], row["per_expert_receives"])))
    changed = list(layouts)
    summaries = {}
    for layer, group in sorted(cases.items()):
        group.sort(key=lambda pair: pair[0]["ordinal"])
        if len(group) < 4:
            continue
        changed[layer], summaries[str(layer)] = choose_layer(layouts[layer], group, policy, torch)
    if not summaries:
        raise ValueError("No layer with enough samples for train and held-out scoring")
    return {"physical_to_logical_map": changed}, {
        "policy_sha256": POLICY_SHA256, "policy_commit": POLICY_COMMIT,
        "initial_placement_sha256": PLACEMENT_SHA256,
        "skew_summary_sha256": sha256(accepted).hexdigest(), "layers": summaries,
        "scope": "CPU expected receive load with equal splitting among expert copies, using alternating batches for training and held-out ranking. Actual dispatch counts, numerical outputs and service times require the SGLang runtime."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("placement", "skew", "policy_path", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result, summary = evaluate(args.placement, args.skew, args.policy_path)
    raw = (json.dumps(result, separators=(",", ":")) + "\n").encode()
    args.output.write_bytes(raw)
    summary["candidate_placement_sha256"] = sha256(raw).hexdigest()
    print(json.dumps(summary, indent=2, allow_nan=False))
