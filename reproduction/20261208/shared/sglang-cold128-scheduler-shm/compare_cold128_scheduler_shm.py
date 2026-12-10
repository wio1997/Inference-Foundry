"""Independently compare the cold-128K scheduler exchange scoring windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from stage_cold128_scheduler_shm import CONTROLS, PROFILE


TARGETS = {
    32768: {"output_tps": 618.521008247063, "ttft_mean_ms": 3452.3333333333335,
            "ttft_p99_ms": 7966.533333333333, "tpot_mean_ms": 18.2, "tpot_p99_ms": 30.866666666666664},
    131072: {"output_tps": 234.37353219265984, "ttft_mean_ms": 16388.066666666666,
             "ttft_p99_ms": 36559.46666666667, "tpot_mean_ms": 40.53333333333333,
             "tpot_p99_ms": 78.73333333333333},
    262144: {"output_tps": 164.2437922518834, "ttft_mean_ms": 32316.0,
             "ttft_p99_ms": 69721.0, "tpot_mean_ms": 57.26666666666667, "tpot_p99_ms": 104.2},
}


def report(accepted, walltime, profile):
    raw = accepted.read_bytes()
    item, = (v for v in json.loads(raw)["formal_metrics"] if v["input_tokens"] == profile)
    expected_tps = 32 * 1024 / walltime
    if abs(item["duration_s"] - walltime) > 0.001 or abs(item["aggregate_output_tokens_per_s"] - expected_tps) > 0.001:
        raise ValueError("Accepted aggregates differ from the original SQLite timestamps")
    return {"output_tps": expected_tps, **{key: item[key] for key in TARGETS[profile] if key != "output_tps"}}


def compare(job, control, formal, timeline, phases, profile=PROFILE):
    assert (job / "trial.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    _, _, control_accepted, control_quality = CONTROLS[profile]
    paths = []
    for stage in (control, candidate):
        assert sha256((stage / f"fixed-answer-{profile}.json").read_bytes()).hexdigest() == control_quality
        path, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        paths.append(path)
    old, old_sha = formal(paths[0], timeline, profile)
    new, new_sha = formal(paths[1], timeline, profile)
    assert old_sha == control_accepted and old.keys() == new.keys() and len(new) == 32
    waves = [set(sorted(stream, key=lambda k: stream[k][0])[:16]) for stream in (old, new)]

    proof = (job / "formal-exchange-hits.json").read_bytes()
    seen = json.loads(proof)
    assert seen["accepted_phases_sha256"] == new_sha and seen["fixed_answer_sha256"] == control_quality
    assert set(map(int, seen["formal_counts_by_rank"])) == set(range(16))
    states = [phases(stream) for stream in (old, new)]
    walls = [sum(durations.values()) for durations in states]
    before, after = [report(path, wall, profile) for path, wall in zip(paths, walls)]
    passed = {metric: (after[metric] >= target if metric == "output_tps" else after[metric] <= target)
              for metric, target in TARGETS[profile].items()}
    return {"control_accepted_sha256": old_sha, "candidate_accepted_sha256": new_sha,
            "fixed_answer_sha256": control_quality, "activation_sha256": sha256(proof).hexdigest(),
            "identical_frozen_inputs": 32, "matched_initial_16": len(waves[0] & waves[1]),
            "wall_seconds": {"control": walls[0], "candidate": walls[1]},
            "metrics": {"control": before, "candidate": after, "thresholds": TARGETS[profile], "passed": passed},
            "client_phases_seconds": {"control": states[0], "candidate": states[1],
                                      "candidate_minus_control": {k: states[1][k] - v for k, v in states[0].items()}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("job", "control", "formal_reader", "timeline_reader", "phase_reader"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--profile", type=int, choices=tuple(CONTROLS), default=PROFILE)
    args = parser.parse_args()
    print(json.dumps(compare(args.job, args.control, run_path(str(args.formal_reader))["formal"],
                             run_path(str(args.timeline_reader))["load_times"],
                             run_path(str(args.phase_reader))["phases"], args.profile), indent=2))
