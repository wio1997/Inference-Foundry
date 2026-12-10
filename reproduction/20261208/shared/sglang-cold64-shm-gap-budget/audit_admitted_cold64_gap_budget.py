"""Bind the admitted 64K SQLite window to a mixed-gap counterfactual."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


ACCEPTED = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
TARGETS = "f48b36767348322d94e27e5ffdeca4e1b678ea334973276725553a814627c848"


def summarize(accepted, targets, math, formal, timeline):
    goals = targets.read_bytes()
    assert sha256(goals).hexdigest() == TARGETS
    row, = (item for item in json.loads(goals)["profiles"] if item["input_tokens"] == 65536)
    raw, digest = formal(accepted, timeline, 65536)
    assert digest == ACCEPTED and len(raw) == 32
    calculate = math["audit"]
    calculate.__globals__["ACCEPTED"][65536] = ACCEPTED
    result = calculate(accepted, 65536, row["metrics"], formal, timeline)
    origin = min(t[0] for t in raw.values())
    requests = {key: tuple(t - origin for t in v) for key, v in raw.items()}
    first_wave = set(sorted(requests, key=lambda key: requests[key][0])[:16])
    gaps = math["mixed_gaps"](list(requests.values()))
    cap = result["largest_cap_meeting_all_five"]["cap_s"]
    measured = []
    for begin, end, mixed in gaps:
        changed = max(mixed, begin + cap)
        if changed >= end:
            continue
        requests_waiting = [key for key, t in requests.items() if t[0] < end and changed < t[1]]
        waiting_time = sum(min(end, requests[key][1]) - max(changed, requests[key][0]) for key in requests_waiting)
        producing_throughout = [key for key, t in requests.items() if t[1] <= begin and end <= t[-1]]
        measured.append({
            "from_seconds": begin, "to_seconds": end, "affected_seconds": end - changed,
            "waiting_requests": len(requests_waiting), "ttft_seconds_across_waiting_requests": waiting_time,
            "producing_requests": len(producing_throughout),
            "first_wave_producing_requests": len(first_wave.intersection(producing_throughout)),
        })
    assert len(measured) == result["largest_cap_meeting_all_five"]["modified_global_gaps"]
    return {"scope": "Fixed client request order, timings outside mixed silence and output lengths. Scenario for prioritization, without assuming any device work can be removed.",
            "joint_targets_sha256": TARGETS, "profile": result,
            "largest_waiting_contributions": sorted(measured, key=lambda g: -g["ttft_seconds_across_waiting_requests"])[:8]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "targets", "replay", "formal_reader", "timeline_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.accepted, args.targets, run_path(str(args.replay)),
                               run_path(str(args.formal_reader))["formal"],
                               run_path(str(args.timeline_reader))["load_times"]), indent=2))
