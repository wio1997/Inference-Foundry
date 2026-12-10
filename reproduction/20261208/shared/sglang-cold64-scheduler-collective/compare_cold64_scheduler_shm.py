"""Evaluate the shared exchange with the admitted cold-64K scoring window."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


CONTROL = "1f375085a35bdd3b5020cf7c454f600d110ecbf2eab2d5d8d63a7fa6e4dffeb5"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def compare(job, control, audit, formal, load_times, phases, expected_control=CONTROL):
    assert (job / "trial.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    for stage in (control, candidate):
        assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    before, after = map(audit["accepted"], (control, candidate))
    old, old_digest = formal(before, load_times, 65536)
    new, new_digest = formal(after, load_times, 65536)
    assert old_digest == expected_control and old.keys() == new.keys() and len(old) == 32
    waves = [set(sorted(stream, key=lambda key: stream[key][0])[:16]) for stream in (old, new)]
    assert waves[0] == waves[1]

    observed = (job / "formal-exchange-hits.json").read_bytes()
    hits = json.loads(observed)
    assert hits["accepted_phases_sha256"] == new_digest and hits["fixed_answer_sha256"] == QUALITY
    assert set(map(int, hits["formal_counts_by_rank"])) == set(range(16))
    original, optimized = phases(old), phases(new)
    duration, candidate_duration = sum(original.values()), sum(optimized.values())
    control_metrics = audit["latency"](before, duration)
    candidate_metrics = audit["latency"](after, candidate_duration)
    thresholds = audit["TARGETS"]
    flags = {name: (candidate_metrics[name] >= limit if name == "output_tps" else candidate_metrics[name] <= limit)
             for name, limit in thresholds.items()}
    return {
        "control_accepted_sha256": old_digest, "candidate_accepted_sha256": new_digest,
        "fixed_answer_sha256": QUALITY, "activation_sha256": sha256(observed).hexdigest(),
        "matched_frozen_inputs": len(new), "matched_initial_16": len(waves[0]),
        "formal_exchange_counts": hits["formal_counts_by_rank"],
        "wall_seconds": {"control": duration, "candidate": candidate_duration},
        "metrics": {"control": control_metrics, "candidate": candidate_metrics, "thresholds": thresholds,
                    "candidate_pass": flags},
        "client_phases_seconds": {"control": original, "candidate": optimized,
                                  "candidate_minus_control": {key: optimized[key] - value
                                                              for key, value in original.items()}},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("job", "control", "audit", "formal_reader", "timeline_reader", "phase_reader"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--control-accepted-sha256", default=CONTROL)
    args = parser.parse_args()
    print(json.dumps(compare(args.job, args.control, run_path(str(args.audit)),
                             run_path(str(args.formal_reader))["formal"],
                             run_path(str(args.timeline_reader))["load_times"],
                             run_path(str(args.phase_reader))["phases"], args.control_accepted_sha256), indent=2))
