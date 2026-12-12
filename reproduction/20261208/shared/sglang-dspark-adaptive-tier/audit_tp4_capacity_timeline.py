"""Compare independently qualified cold 64K capacity runs."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from audit_tp4_adaptive_pair_timeline import phases


def stream_data(job, expected, reader):
    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(job)
    assert (stage / "formal.exit").read_text().strip() == "0"
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    values, signature = reader(receipt, load_times, 65536)
    assert signature == expected
    return values


def audit(low, high, formal_reader):
    assert (low / "pair.exit").read_text().strip() == "0"
    assert (high / "run.exit").read_text().strip() == "0"
    a = json.loads((low / "paired.json").read_bytes())["candidate"]
    b = json.loads((high / "qualified.json").read_bytes())
    assert a["fixed_answer_sha256"] == b["fixed_answer_sha256"]
    assert b["reported_kv_capacity_per_dp"] == 950016
    reader = run_path(str(formal_reader))["formal"]
    left = stream_data(low, a["accepted_sha256"], reader)
    right = stream_data(high, b["accepted_sha256"], reader)
    assert len(left) == 32 and left.keys() == right.keys()
    left_first = set(sorted(left, key=lambda key: left[key][0])[:16])
    right_first = set(sorted(right, key=lambda key: right[key][0])[:16])
    left_phase, right_phase = phases(left), phases(right)
    assert abs(sum(left_phase.values()) - a["wall_s"]) < .001
    assert abs(sum(right_phase.values()) - b["wall_s"]) < .001
    return {
        "scope": "Independent no-probe candidates on the same host in separate windows. The timing difference does not isolate the effect of KV capacity.",
        "source_800k_accepted_sha256": a["accepted_sha256"], "source_950016_accepted_sha256": b["accepted_sha256"],
        "same_initial_set": left_first == right_first, "shared_requests": len(left),
        "capacity_800k_phase_s": left_phase, "capacity_950016_phase_s": right_phase,
        "change_phase_s": {key: right_phase.get(key, 0) - left_phase.get(key, 0)
                           for key in sorted(left_phase.keys() | right_phase.keys())},
        "same_last_request": max(left, key=lambda key: left[key][-1]) == max(right, key=lambda key: right[key][-1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("low", "high", "formal_reader"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
