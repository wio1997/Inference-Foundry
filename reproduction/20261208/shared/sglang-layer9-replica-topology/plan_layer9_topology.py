"""Build two cap-preserving variants that keep moved routes inside their source DP."""

import argparse
import json
from pathlib import Path


def plan(reference, fixture, receivers):
    source_slot, _, count = reference["physical_slot_moves"][0]
    if len(reference["physical_slot_moves"]) != 1 or fixture["layer"] != 9:
        raise ValueError("Expected the measured layer-9 single-source move")
    after = list(reference["before"])
    cap = max(reference["after"])
    placement = fixture["logical_placement_before"]
    source_rank = source_slot // 25
    moves = []
    for target in receivers:
        if target == source_rank or target // 4 != source_rank // 4:
            raise ValueError("Alternative must keep the exact logical expert in the same DP group")
        slot, = (i for i in range(target * 25, (target + 1) * 25) if placement[i] == placement[source_slot])
        available = min(count, cap - after[target])
        if available > 0:
            after[source_rank] -= available
            after[target] += available
            moves.append([source_slot, slot, available])
            count -= available
    if count != 0 or max(after) != cap:
        raise ValueError("Plan did not preserve the total moved routes and global receive cap")
    return {**reference, "scope": "Only existing replicas in the original destination owner's DP group.",
            "after": after, "physical_slot_moves": moves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("receivers", nargs="+", type=int)
    cfg = parser.parse_args()
    print(json.dumps(plan(json.loads(cfg.reference.read_bytes()), json.loads(cfg.fixture.read_bytes()),
                          cfg.receivers), indent=2))
