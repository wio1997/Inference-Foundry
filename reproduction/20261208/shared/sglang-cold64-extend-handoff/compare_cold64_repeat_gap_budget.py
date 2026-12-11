"""Measure fixed-order mixed-silence budgets in two original 8192 runs."""

import argparse
import json
from pathlib import Path
from runpy import run_path


EXPECTED = {
    "admitted": "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714",
    "repeat": "a895d78c865e0bf43978d527a3a981d6f7e3bea9f1af865f0e98b6a4efba74a8",
}


def budget(requests, targets, api):
    gaps = api["mixed_gaps"](requests)
    cut = sorted(row[0] for row in requests)[16]
    largest = max(end - start for start, end, _ in gaps)
    scenarios = {
        "before_first_refill": [(a, min(b, cut), c) for a, b, c in gaps if c < cut],
        "after_first_refill": [(a, b, max(c, cut)) for a, b, c in gaps if b > cut],
        "whole_mixed_window": gaps,
    }

    def evaluate(eligible, cap):
        metrics = api["calculate"](requests, eligible, cap)
        metrics["passes"] = {
            key: metrics[key] >= value if key == "output_tps" else metrics[key] <= value
            for key, value in targets.items()
        }
        return metrics

    result = {}
    for label, eligible in scenarios.items():
        cap = api["find_cap"](lambda value: all(evaluate(eligible, value)["passes"].values()), largest)
        result[label] = {
            "all_gates_cap_s": cap,
            "at_all_gates_cap": None if cap is None else evaluate(eligible, cap),
            "if_all_eligible_silence_deleted": evaluate(eligible, 0.0),
        }
    return {"original": evaluate(gaps, largest), "by_mix_window": result}


def compare(admitted, repeat, tools, replay, control_budget):
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    imported = run_path(str(replay))
    reference = json.loads(control_budget.read_bytes())["profile"]
    targets = reference["targets"]
    output, cohorts = {}, []
    for label, stage in (("admitted", admitted), ("repeat", repeat)):
        accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        rows, digest = formal(accepted, times, 65536)
        assert digest == EXPECTED[label]
        clients = sorted(rows, key=lambda key: rows[key][0])
        cohorts.append((set(clients[:16]), set(clients[16:])))
        origin = rows[clients[0]][0]
        relative = [tuple(t - origin for t in rows[key]) for key in clients]
        output[label] = {"accepted_sha256": digest, **budget(relative, targets, imported)}
    assert cohorts[0] == cohorts[1]
    retained = output["admitted"]["by_mix_window"]["whole_mixed_window"]
    exact = reference["largest_cap_meeting_all_five"]["cap_s"]
    assert abs(retained["all_gates_cap_s"] - exact) < 1e-6
    return {"scope": "Fixed request order and unchanged other intervals on two original cold-64K runs. Caps quantify optimistic time budgets.",
            "matched_first_wave": 16, "matched_refill_wave": 16, "targets": targets, **output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("admitted", "repeat", "tools", "replay", "control_budget"):
        parser.add_argument(key, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
