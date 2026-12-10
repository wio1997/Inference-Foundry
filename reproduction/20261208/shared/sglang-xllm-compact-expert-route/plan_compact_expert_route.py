"""Plan 24 logical experts per EP rank while retaining the current 25-slot path."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random


PLACEMENT_SHA = "7411c5d7143c5103b8b4a6b53f43abb225701e9abc9b2c5f8ec5b9e5ff7e41fe"
EP = 16
CURRENT = 25
COMPACT = 24
EXPERTS = EP * COMPACT
EXPERT_INT8_BYTES = 5120 * 4608 + 2304 * 5120


def owners_for(physical):
    by_logical = defaultdict(list)
    for slot, logical in enumerate(physical):
        by_logical[logical].append(slot)
    assert set(by_logical) == set(range(EXPERTS))
    return by_logical


def balance_vacancies(compact, vacancies, owners, copied):
    """Move vacancies along alternating resident assignments to reduce peak copies."""
    while True:
        demand = copied + Counter(slot // COMPACT for slot in vacancies)
        improved = False
        for vacancy in sorted(vacancies, key=lambda slot: (-demand[slot // COMPACT], slot)):
            origin = vacancy // COMPACT
            queue = deque([origin])
            parent = {origin: None}
            while queue:
                rank = queue.popleft()
                for slot, expert in enumerate(compact):
                    peer = slot // COMPACT
                    if expert is not None and peer not in parent and rank in owners[expert]:
                        parent[peer] = (rank, slot)
                        queue.append(peer)
            target = min(parent, key=lambda rank: (demand[rank], rank))
            if demand[origin] - demand[target] < 2:
                continue
            path = []
            rank = target
            while rank != origin:
                rank, slot = parent[rank]
                path.append(slot)
            vacancies.remove(vacancy)
            for slot in reversed(path):
                compact[vacancy], compact[slot] = compact[slot], None
                vacancy = slot
            vacancies.add(vacancy)
            improved = True
            break
        if not improved:
            return


def canonical_placement(physical, copied_by_rank):
    """Find a maximum assignment to native owners, then fill vacant slots."""
    assert len(physical) == EP * CURRENT
    by_logical = owners_for(physical)
    owners = {expert: sorted({slot // CURRENT for slot in copies}) for expert, copies in by_logical.items()}
    rank_slots = [list(range(rank * COMPACT, (rank + 1) * COMPACT)) for rank in range(EP)]
    compact = [None] * EXPERTS

    def populate(expert, seen):
        for rank in owners[expert]:
            if rank in seen:
                continue
            seen.add(rank)
            for slot in rank_slots[rank]:
                if compact[slot] is None:
                    compact[slot] = expert
                    return True
            for slot in rank_slots[rank]:
                if populate(compact[slot], seen):
                    compact[slot] = expert
                    return True
        return False

    missing = [expert for expert in sorted(owners, key=lambda key: (len(owners[key]), key))
               if not populate(expert, set())]
    vacancies = {slot for slot, expert in enumerate(compact) if expert is None}
    assert len(missing) == len(vacancies)
    # The alternating reachable neighborhood certifies the minimum number of copies.
    reachable_experts = set(missing)
    reachable_ranks = set()
    pending = deque(missing)
    while pending:
        for rank in owners[pending.popleft()]:
            if rank in reachable_ranks:
                continue
            reachable_ranks.add(rank)
            for slot in rank_slots[rank]:
                expert = compact[slot]
                assert expert is not None
                if expert not in reachable_experts:
                    reachable_experts.add(expert)
                    pending.append(expert)
    assert len(reachable_experts) - COMPACT * len(reachable_ranks) == len(missing)
    balance_vacancies(compact, vacancies, owners, copied_by_rank)
    migrated = []
    for expert in missing:
        slot = min(vacancies, key=lambda item: (copied_by_rank[item // COMPACT], item))
        vacancies.remove(slot)
        target_rank = slot // COMPACT
        assert target_rank not in owners[expert]
        compact[slot] = expert
        copied_by_rank[target_rank] += 1
        migrated.append((slot, expert))

    assert set(compact) == set(by_logical)
    destinations = {expert: slot for slot, expert in enumerate(compact)}
    compact_to_old = []
    for slot, expert in enumerate(compact):
        choices = by_logical[expert]
        rank = slot // COMPACT
        compact_to_old.append(min(choices, key=lambda old: (old // CURRENT != rank, old)))
    old_to_compact = [destinations[expert] for expert in physical]
    assert all(physical[source] == logical for source, logical in zip(compact_to_old, compact))
    assert all(compact[slot] == old for slot, old in zip(old_to_compact, physical))
    assert sum(old // CURRENT != slot // COMPACT for slot, old in enumerate(compact_to_old)) == len(migrated)
    return compact, compact_to_old, old_to_compact, migrated


def verify_routes(physical, remap, compact):
    rng = Random(18)
    routes_tested = 0
    for rows in (0, 1, 5, 20, 32, 256):
        for _ in range(rows):
            original = rng.sample(range(EP * CURRENT), 6)
            probs = [rng.randrange(0, 1000) for _ in original]
            before = list(zip((physical[slot] for slot in original), probs))
            after = list(zip((compact[remap[slot]] for slot in original), probs))
            assert before == after
            routes_tested += 1
    return routes_tested


def plan(raw, include_tables=False):
    assert sha256(raw).hexdigest() == PLACEMENT_SHA
    physical_layers = json.loads(raw)["physical_to_logical_map"]
    assert len(physical_layers) == 40
    copied = Counter()
    summaries, tables = [], []
    for layer, physical in enumerate(physical_layers):
        compact, old, remap, moved = canonical_placement(physical, copied)
        test_rows = verify_routes(physical, remap, compact)
        summaries.append({"layer": layer, "cross_rank_expert_copies": len(moved),
                          "synthetic_top6_rows_verified": test_rows})
        if include_tables:
            tables.append({"layer": layer, "compact_to_old_slot": old, "old_to_compact_slot": remap})
    result = {
        "scope": "Frozen placement only. Copies count the minimum required by 24 expert slots per rank. "
                 "Weight-byte estimates are INT8 payload only. No ACL tensor layout or device performance was tested.",
        "placement_sha256": PLACEMENT_SHA,
        "all_layers": summaries,
        "layers_without_cross_rank_copies": sum(row["cross_rank_expert_copies"] == 0 for row in summaries),
        "cross_rank_expert_copies": sum(copied.values()),
        "copies_by_rank": {rank: copied[rank] for rank in range(EP)},
        "max_int8_weight_bytes_per_rank": max(copied.values(), default=0) * EXPERT_INT8_BYTES,
    }
    if include_tables:
        result["tables"] = tables
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--include-tables", action="store_true")
    args = parser.parse_args()
    print(json.dumps(plan(args.placement.read_bytes(), args.include_tables), indent=2))
