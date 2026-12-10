"""Estimate how much observed mixed silence would need to shrink in a cold-64K score."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def estimate(pair_audit, accepted, tools, replay, comparison):
    claim = json.loads(pair_audit.read_bytes())[comparison]
    math = run_path(str(replay))
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    actual, pin = formal(accepted, timeline, 65536)
    assert pin == claim["candidate_accepted_sha256"]
    origin = min(frame[0] for frame in actual.values())
    rows = [tuple(point - origin for point in points) for points in actual.values()]
    gaps = math["mixed_gaps"](rows)
    largest = max(right - left for left, right, _ in gaps)
    targets = claim["metrics"]["thresholds"]

    def simulate(cap):
        data = math["calculate"](rows, gaps, cap)
        data["passed"] = {key: data[key] >= value if key == "output_tps" else data[key] <= value
                          for key, value in targets.items()}
        return {"cap_s": cap, **data}

    observed = simulate(largest)
    for name, measured in claim["metrics"]["candidate"].items():
        tolerance = 0.001 if name == "output_tps" else 0.051
        assert abs(observed[name] - measured) < tolerance, name
    aims = {
        "throughput_only": lambda cap: simulate(cap)["passed"]["output_tps"],
        "all_five": lambda cap: all(simulate(cap)["passed"].values()),
    }
    scenarios = {}
    for key, predicate in aims.items():
        cap = math["find_cap"](predicate, largest)
        scenarios[key] = simulate(cap) if cap is not None else None
    return {
        "accepted_phases_sha256": pin,
        "independent_score_sha256": sha256(pair_audit.read_bytes()).hexdigest(),
        "comparison": comparison,
        "replay_code_sha256": sha256(replay.read_bytes()).hexdigest(),
        "observed": observed,
        "scenarios": scenarios,
        "targets": targets,
        "scope": "Optimistic fixed-order compression of mixed no-frame intervals. The calculation does not measure removable device time.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("pair_audit", "accepted", "tools", "replay"):
        p.add_argument(arg, type=Path)
    p.add_argument("--comparison", default="deterministic_all_reduce_vs_original",
                   choices=("deterministic_all_reduce_vs_original", "reduce_scatter_vs_deterministic_all_reduce",
                            "scoped_vs_global"))
    a = p.parse_args()
    print(json.dumps(estimate(a.pair_audit, a.accepted, a.tools, a.replay, a.comparison),
                     indent=2, allow_nan=False))
