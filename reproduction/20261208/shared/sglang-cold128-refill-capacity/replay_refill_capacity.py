"""Replay historical router observations while holding observed loads fixed."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace


def replay(audit, acceptance, baseline, candidate):
    original = run_path(str(baseline))["RefillRouter"]()
    changed = run_path(str(candidate))["RefillRouter"]()
    source = audit.read_bytes()
    receipt = next(row["SQLite_timestamp_contract"] for row in json.loads(acceptance.read_bytes())["phase_checks"]
                   if row["phase"] == "formal" and row["input_tokens"] == 131072)
    start, end = receipt["SQLite_first_request_wall"], receipt["SQLite_last_request_wall"]
    actual_counts, alternate_counts = Counter(), Counter()
    eligible = []
    formal_index = 0
    for row in map(json.loads, source.splitlines()):
        now = row["wall"]
        loads = [SimpleNamespace(dp_rank=load["dp"], timestamp=load["timestamp"],
                                 num_running_reqs=load["running"], num_waiting_reqs=load["waiting"],
                                 max_running_requests=load["max_running"]) for load in row["scheduler_loads"]]
        observed = (row["selected"], row["cycle_fallback"], row["reason"])
        old = original.pick(row["preferred"], range(4), loads, now)
        if old != observed:
            raise ValueError(f"Replay does not match native routing on row {formal_index}: {old}, {observed}")
        target, fallback, reason = changed.pick(row["preferred"], range(4), loads, now)
        if not start <= now <= end:
            continue
        formal_index += 1
        actual_counts[old[0]] += 1
        alternate_counts[target] += 1
        if target != old[0]:
            assert formal_index > 16
            eligible.append({"request_ordinal": formal_index, "elapsed_s": now - start,
                             "observed_dp": old[0], "replayed_dp": target, "fallback_dp": fallback,
                             "reason": reason,
                             "scheduler_loads": [
                                 {"dp": load.dp_rank, "freshness_s": now - load.timestamp,
                                  "running": load.num_running_reqs, "waiting": load.num_waiting_reqs,
                                  "capacity": load.max_running_requests} for load in loads]})
    assert formal_index == 32 and actual_counts == alternate_counts == {rank: 8 for rank in range(4)}
    return {
        "scope": "Source-verified route decisions replayed chronologically against observed scheduler snapshots. Rerouting changes later real snapshots, so this fixture predicts neither actual dispatch nor end-to-end latency.",
        "route_log_sha256": sha256(source).hexdigest(),
        "accepted_phases_sha256": sha256(acceptance.read_bytes()).hexdigest(),
        "original_router_sha256": sha256(baseline.read_bytes()).hexdigest(),
        "proposed_router_sha256": sha256(candidate.read_bytes()).hexdigest(),
        "formal_routes": formal_index, "first_16_unchanged": True,
        "original_dp_counts": dict(actual_counts), "replayed_dp_counts": dict(alternate_counts),
        "changed_routes": eligible,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "acceptance", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(**vars(args)), indent=2))
