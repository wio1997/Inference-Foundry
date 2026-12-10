"""Estimate how much mixed client silence must shrink on the fresh control."""

import argparse
from pathlib import Path
from runpy import run_path
import json


def audit(job, replay_path, formal_path, timeline_path):
    paired = json.loads((job / "paired-placements.json").read_bytes())
    goals = dict(paired["thresholds"])
    goals["output_tps"] = goals.pop("aggregate_output_tokens_per_s")
    replay = run_path(str(replay_path))
    formal = run_path(str(formal_path))["formal"]
    timeline = run_path(str(timeline_path))["load_times"]
    control = Path((job / "control.path").read_text().strip())
    table, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw, digest = formal(table, timeline, 131072)
    assert digest == paired["results"]["control"]["accepted_sha256"]
    rows = sorted(raw.values(), key=lambda x: x[0])
    base = rows[0][0]
    rows = [tuple(t - base for t in seq) for seq in rows]
    first_wave = max(row[1] for row in rows[:16])
    gaps = replay["mixed_gaps"](rows)
    early = [g for g in gaps if g[1] <= first_wave]
    late = [g for g in gaps if g[0] >= first_wave]
    assert len(early) + len(late) == len(gaps)
    original = replay["calculate"](rows, [], 0)
    claimed = dict(paired["results"]["control"]["metrics"])
    claimed["output_tps"] = claimed.pop("aggregate_output_tokens_per_s")
    assert abs(original["output_tps"] - claimed["output_tps"]) < .001
    assert all(abs(original[k] - claimed[k]) < .051 for k in claimed if k != "output_tps")

    def scenario(records):
        def at(cap):
            metrics = replay["calculate"](rows, records, cap)
            passed = {k: metrics[k] >= v if k == "output_tps" else metrics[k] <= v for k, v in goals.items()}
            return {"cap_s": cap, **metrics, "passed": passed}

        longest = max(end - start for start, end, _ in records)
        cap = replay["find_cap"](lambda point: all(at(point)["passed"].values()), longest)
        return {"gaps": len(records), "max_gap_s": longest, "delete_all": at(0),
                "largest_cap_meeting_all": at(cap) if cap is not None else None}

    return {"scope": "Counterfactual fixed-order client time-axis compression. Only included portions of mixed gaps are shortened.",
            "accepted_sha256": digest, "thresholds": goals, "original": original, "initial_wave_last_first_token_s": first_wave,
            "early_mixed": scenario(early), "late_mixed": scenario(late), "all_mixed": scenario(gaps)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "replay_path", "formal_path", "timeline_path"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
