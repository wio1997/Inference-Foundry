"""Recompute cold-64K phase timing after the steady-state QLI length omission."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


CONTROL = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def compare(job, control, audit, formal, timeline, phase_seconds):
    assert (job / "trial.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    for stage in (control, candidate):
        assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    paths = [audit["accepted"](p) for p in (control, candidate)]
    baseline, baseline_sha = formal(paths[0], timeline, 65536)
    new, new_sha = formal(paths[1], timeline, 65536)
    assert baseline_sha == CONTROL and baseline.keys() == new.keys() and len(new) == 32
    waves = [set(sorted(points, key=lambda key: points[key][0])[:16]) for points in (baseline, new)]

    raw = (job / "formal-activation.json").read_bytes()
    proof = json.loads(raw)
    assert proof["accepted_phases_sha256"] == new_sha
    activation = proof["formal_activation"]
    assert set(activation) == {"scheduler", "mode3_omission"}
    assert all(set(map(int, per_rank)) == set(range(16)) for per_rank in activation.values())
    states = [phase_seconds(points) for points in (baseline, new)]
    walls = [sum(timing.values()) for timing in states]
    before, after = [audit["latency"](path, duration) for path, duration in zip(paths, walls)]
    thresholds = audit["TARGETS"]
    passed = {metric: (after[metric] >= target if metric == "output_tps" else after[metric] <= target)
              for metric, target in thresholds.items()}
    return {"control_accepted_sha256": baseline_sha, "candidate_accepted_sha256": new_sha,
            "fixed_answer_sha256": QUALITY, "formal_activation_sha256": sha256(raw).hexdigest(),
            "matched_frozen_inputs": len(new), "matched_initial_16": len(waves[0] & waves[1]),
            "wall_seconds": {"control": walls[0], "candidate": walls[1]},
            "metrics": {"control": before, "candidate": after, "thresholds": thresholds, "passed": passed},
            "client_phase_seconds": {"control": states[0], "candidate": states[1],
                                     "candidate_minus_control": {key: states[1][key] - value
                                                                 for key, value in states[0].items()}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "control", "audit", "formal_reader", "timeline_reader", "phase_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.job, args.control, run_path(str(args.audit)),
                             run_path(str(args.formal_reader))["formal"],
                             run_path(str(args.timeline_reader))["load_times"],
                             run_path(str(args.phase_reader))["phases"]), indent=2))
