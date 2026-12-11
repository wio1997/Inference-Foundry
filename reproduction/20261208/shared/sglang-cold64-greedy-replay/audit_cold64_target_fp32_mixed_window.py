"""Split the observed cold 64K mixed-gap budget at the first refill submission."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def audit(job, tools, solver, replay):
    stage = Path((job / "candidate.path").read_text().strip())
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    score = job / "formal-audit.json"
    model = run_path(str(replay))
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    budget = run_path(str(solver))["estimate"](score, accepted, tools, replay, "against_current_selected")
    streams, pin = reader(accepted, timeline, 65536)
    assert pin == budget["accepted_phases_sha256"]
    assert len(streams) == 32
    origin = min(row[0] for row in streams.values())
    requests = sorted(tuple(t - origin for t in row) for row in streams.values())
    refill_start = requests[16][0]
    gaps = model["mixed_gaps"](requests)
    before = [(edge, min(end, refill_start), mixed)
              for edge, end, mixed in gaps if mixed < refill_start]
    after = [(edge, end, max(mixed, refill_start))
             for edge, end, mixed in gaps if end > refill_start]
    cap = budget["scenarios"]["all_five"]["cap_s"]
    early = model["transform"](before, cap)[1]
    late = model["transform"](after, cap)[1]
    assert abs(early + late - budget["scenarios"]["all_five"]["removed_mixed_seconds"]) < 1e-7
    return {
        **budget,
        "phase_cut_s": refill_start,
        "closed_loop_first_completion_s": min(row[-1] for row in requests[:16]),
        "all_five_removed_seconds_before_first_refill": early,
        "all_five_removed_seconds_after_first_refill": late,
        "remove_all_mixed_before_first_refill_only": model["calculate"](requests, before, 0),
        "remove_all_mixed_after_first_refill_only": model["calculate"](requests, after, 0),
        "request_split_solver_sha256": sha256(solver.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "tools", "solver", "replay"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.job, args.tools, args.solver, args.replay), indent=2, allow_nan=False))
