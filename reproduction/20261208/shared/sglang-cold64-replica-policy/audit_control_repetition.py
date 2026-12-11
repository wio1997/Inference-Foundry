"""Compare two same-launch cold-64K controls without mixing in the replica arm."""

import argparse
import json
from pathlib import Path

from audit_replica_policy_phases import common_prefix, read_arm, request_delta, summarize
from verify_replica_launch_scope import normalized_launch


def audit(historical, fresh, tools):
    if any((arm / "formal.exit").read_text().strip() != "0" for arm in (historical, fresh)):
        raise ValueError("Expected two completed control arms")
    if normalized_launch(historical) != normalized_launch(fresh):
        raise ValueError("Expected matching normalized launches")
    a, a_text, a_first, previous = read_arm(historical, tools)
    b, b_text, b_first, current = read_arm(fresh, tools)
    if a.keys() != b.keys() or a_first != b_first:
        raise ValueError("The two controls have different frozen requests or initial waves")
    rows = {key: request_delta(a[key], b[key], a_text[key] == b_text[key],
                               common_prefix(a_text[key], b_text[key]), key) for key in a}
    speeds = {role: 32768 / (max(row[-1] for row in arm.values()) - min(row[0] for row in arm.values()))
              for role, arm in (("historical", a), ("fresh", b))}
    return {"scope": "Frozen same-host rerun with matching normalized Docker launch, no replica override. "
                     "One repetition, descriptive only.",
            "normalized_launch_identical": True, "historical_control": previous, "fresh_control": current,
            "output_tps": speeds, "change_percent": 100 * (speeds["fresh"] / speeds["historical"] - 1),
            "initial_16": summarize([rows[key] for key in a_first]),
            "refill_16": summarize([rows[key] for key in a.keys() - a_first])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "fresh", "tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
