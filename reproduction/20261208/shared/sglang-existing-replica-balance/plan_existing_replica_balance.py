"""Solve the per-owner receive bound using only already deployed expert replicas."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path


WORLD = 16
SLOTS = 25


def rebalance(original, available, cap):
    amounts = {expert: counts.copy() for expert, counts in original.items()}
    owner_load = [sum(counts[owner] for counts in amounts.values()) for owner in range(WORLD)]
    flexible = {owner: [e for e in sorted(available) if len(available[e]) > 1 and owner in available[e]]
                for owner in range(WORLD)}
    while max(owner_load) > cap:
        source = owner_load.index(max(owner_load))
        parents = {source: None}
        queue = deque([source])
        target = None
        while queue and target is None:
            donor = queue.popleft()
            for expert in flexible[donor]:
                if not amounts[expert][donor]:
                    continue
                for receiver in sorted(available[expert]):
                    if receiver in parents:
                        continue
                    parents[receiver] = (donor, expert)
                    if owner_load[receiver] < cap:
                        target = receiver
                        break
                    queue.append(receiver)
                if target is not None:
                    break
        if target is None:
            return None
        transfers = []
        receiver = target
        while receiver != source:
            donor, expert = parents[receiver]
            transfers.append((donor, receiver, expert))
            receiver = donor
        count = min(owner_load[source] - cap, cap - owner_load[target],
                    *(amounts[e][a] for a, _, e in transfers))
        for donor, receiver, expert in transfers:
            amounts[expert][donor] -= count
            amounts[expert][receiver] += count
        owner_load[source] -= count
        owner_load[target] += count
    return amounts, owner_load


def solve(path):
    raw = path.read_bytes()
    fixture = json.loads(raw)
    placement = fixture["logical_placement_before"]
    hist = Counter()
    for row in fixture["ranks"]:
        hist.update(dict(row["histogram"]))
    if (fixture["batch_tokens"] != [8192] * 4 or len(placement) != WORLD * SLOTS
            or sum(hist.values()) != WORLD * 2048 * 6):
        raise ValueError("Expected the measured fully active four-DP shape")
    slots = defaultdict(lambda: defaultdict(list))
    original = defaultdict(Counter)
    for index, expert in enumerate(placement):
        owner = index // SLOTS
        slots[expert][owner].append(index)
        original[expert][owner] += hist[index]
    before = [sum(original[e][owner] for e in original) for owner in range(WORLD)]
    low = (sum(before) + WORLD - 1) // WORLD
    high = max(before)
    while low < high:
        mid = (low + high) // 2
        if rebalance(original, slots, mid) is not None:
            high = mid
        else:
            low = mid + 1
    optimized, after = rebalance(original, slots, low)
    moves = []
    for expert, owners in sorted(slots.items()):
        donors, needs = [], []
        for owner, replicas in sorted(owners.items()):
            delta = original[expert][owner] - optimized[expert][owner]
            if delta < 0:
                needs.append([replicas[0], -delta])
            for slot in replicas:
                count = min(delta, hist[slot])
                if count > 0:
                    donors.append([slot, count])
                    delta -= count
        for source, count in donors:
            for dest in needs:
                take = min(count, dest[1])
                if take:
                    moves.append([source, dest[0], take])
                    count -= take
                    dest[1] -= take
            if count:
                raise ValueError("Unassigned original routes")
        if any(count for _, count in needs):
            raise ValueError("Replica destinations were not filled")
    return {"scope": "Offline assignment over measured histograms. Only existing replicas may receive each logical expert.",
            "fixture_sha256": sha256(raw).hexdigest(), "layer": fixture["layer"], "before": before,
            "after": after, "moved_edges": sum(count for _, _, count in moves), "physical_slot_moves": moves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    print(json.dumps(solve(parser.parse_args().fixture), indent=2))
