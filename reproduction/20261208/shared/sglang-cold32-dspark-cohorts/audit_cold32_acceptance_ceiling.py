"""Bound acceptance-only TPOT improvements on the 32K diagnostic trace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


COHORT_SHA = "f6dece6efb44042e22aed597b5ec5a1eeaa3a47c8b1755c1347e22d10d7ff01b"
TARGETS_SHA = "ee6bf3e1deb5bc6fbed92f03aa97448e0270b2629c9ca82fec791409e3f9366c"
DIAGNOSTIC_LAUNCH_SHA = "66d6549a115595cbd8d0a1a95f54b8f8afa717369d0585844d150377cbe1a271"


def summary(values):
    ordered = sorted(values)
    assert len(ordered) == 32
    return {"mean_tpot_ms": mean(ordered), "p99_tpot_ms": ordered[30] + .69 * (ordered[31] - ordered[30])}


def audit(cohort, targets):
    raw, frozen = cohort.read_bytes(), targets.read_bytes()
    assert (sha256(raw).hexdigest(), sha256(frozen).hexdigest()) == (COHORT_SHA, TARGETS_SHA)
    data = json.loads(raw)
    rows = sorted(data["requests"], key=lambda row: row["client_tpot_ms"], reverse=True)
    assert len(rows) == len({row["input_sha256"] for row in rows}) == data["matched_requests"] == 32
    observed = [row["client_tpot_ms"] for row in rows]
    fast = data["remaining_twenty_four"]["mean_committed_tokens_per_verify"]
    cap = 5
    assert all(0 < row["mean_committed_tokens_per_verify"] <= cap for row in rows)
    ideal = [row["client_tpot_ms"] * row["mean_committed_tokens_per_verify"] / cap for row in rows]
    slow = [row["client_tpot_ms"] * min(1.0, row["mean_committed_tokens_per_verify"] / fast) for row in rows[:8]]
    gate, = (p["metrics"] for p in json.loads(frozen)["profiles"] if p["input_tokens"] == 32768)
    thresholds = {key: gate[key]["fusion_target"] for key in ("tpot_mean_ms", "tpot_p99_ms")}
    return {"scope": "Cold 32K diagnostic request data. In the proportional scenarios, the entire measured post-first-token span scales with verification rounds, including existing stalls. Per-round timing and resulting scheduling are held fixed in this sensitivity calculation.",
            "cohort_sha256": COHORT_SHA, "frozen_targets_sha256": TARGETS_SHA, "diagnostic_launch_sha256": DIAGNOSTIC_LAUNCH_SHA,
            "target_ms": thresholds, "max_committed_tokens_per_verify": cap,
            "observed": summary(observed), "slow_eight_scaled_to_other_cohort_median": summary(slow + observed[8:]),
            "slow_eight_post_first_time_zero": summary([0] * 8 + observed[8:]),
            "all_requests_scaled_to_five_committed_tokens": summary(ideal)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("targets", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
