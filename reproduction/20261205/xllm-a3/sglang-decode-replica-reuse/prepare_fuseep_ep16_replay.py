"""Freeze selected layers from the verified EP16 production route samples."""

import argparse
import hashlib
import json
from pathlib import Path


CASES = ((0, 0), (1, 10), (3, 20), (5, 39))


def prepare(route_dir, evidence, all_windows=False):
    verified = json.loads(evidence.read_bytes())
    by_ordinal = {window["ordinal"]: window for window in verified["complete"]}
    selected = CASES
    if all_windows:
        if set(by_ordinal) != set(range(6)):
            raise ValueError("Expected all six verified EP16 windows")
        selected = [(ordinal, layer) for ordinal in range(6) for layer in (0, 10, 20, 39)]
    cases = []
    for ordinal, layer in selected:
        window = by_ordinal[ordinal]
        ranks = []
        for rank in range(16):
            raw = (route_dir / f"ep{rank:02d}-replay{ordinal:02d}.json").read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != window["sample_sha256_by_rank"][str(rank)]:
                raise ValueError("Route capture changed after the full EP16 audit")
            info = json.loads(raw)
            ids, active = (info[key][layer] for key in ("physical_ids", "active_rows"))
            if len(ids) != len(active) or not 0 < len(ids) <= 20 or any(len(row) != 6 for row in ids):
                raise ValueError("Unexpected small-batch FuseEP route shape")
            ranks.append({"ids": ids, "active": active, "source_sha256": sha})
        cases.append({"ordinal": ordinal, "layer": layer, "global_dp_rows": window["global_dp_rows"], "ranks": ranks})
    return {"audited_routes_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routes", "audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--all-windows", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as output:
        output.write(json.dumps(prepare(args.routes, args.audit, args.all_windows), indent=2) + "\n")
