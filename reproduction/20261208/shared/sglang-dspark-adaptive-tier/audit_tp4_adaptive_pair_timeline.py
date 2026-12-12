"""Compare the no-probe cold 64K pair by client phase and request cohort."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def phases(streams):
    events = defaultdict(lambda: [0, 0])
    for times in streams.values():
        submit, first, end = times[0], times[1], times[-1]
        assert submit < first < end
        events[submit][0] += 1
        events[first][0] -= 1
        events[first][1] += 1
        events[end][1] -= 1
    elapsed = Counter()
    waiting = streaming = 0
    prior = min(events)
    for timestamp, changes in sorted(events.items()):
        if waiting and streaming:
            key = "mixed"
        elif waiting:
            key = "waiting_only"
        elif streaming:
            key = "streaming_only"
        else:
            key = "idle"
        elapsed[key] += timestamp - prior
        waiting += changes[0]
        streaming += changes[1]
        assert min(waiting, streaming) >= 0 and waiting + streaming <= 16
        prior = timestamp
    assert waiting == streaming == 0
    return dict(elapsed)


def compare(job, read_formal):
    assert (job / "pair.exit").read_text().strip() == "0"
    paired = json.loads((job / "paired.json").read_bytes())
    streams, phase_stats = {}, {}
    for role in ("control", "candidate"):
        stage = Path((job / (role + ".path")).read_text().strip()).resolve(strict=True)
        stage.relative_to(job)
        accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
        times, signature = read_formal(accepted, load_times, 65536)
        assert signature == paired[role]["accepted_sha256"]
        stats = phases(times)
        assert abs(sum(stats.values()) - paired[role]["wall_s"]) < .001
        streams[role], phase_stats[role] = times, stats
    a, b = streams["control"], streams["candidate"]
    assert a.keys() == b.keys() and len(a) == 32
    initial = set(sorted(a, key=lambda key: a[key][0])[:16])
    assert initial == set(sorted(b, key=lambda key: b[key][0])[:16])
    groups = {}
    for name, keys in (("first_wave", initial), ("refill", a.keys() - initial)):
        delta = {"first_token_wait": [], "post_first_token": []}
        for key in keys:
            before, after = a[key], b[key]
            delta["first_token_wait"].append((after[1] - after[0]) - (before[1] - before[0]))
            delta["post_first_token"].append((after[-1] - after[1]) - (before[-1] - before[1]))
        groups[name] = {"matched_requests": len(keys),
                        **{metric: {"median_delta_s": median(values), "improved_requests": sum(x < 0 for x in values)}
                           for metric, values in delta.items()}}
    return {
        "scope": "Client occupancy and paired requests in stable no-probe windows. Changes may reflect altered scheduling or accepted tokens.",
        "arm_accepted_sha256": {role: paired[role]["accepted_sha256"] for role in streams},
        "phase_seconds": phase_stats,
        "candidate_minus_control_phase_seconds": {
            phase: phase_stats["candidate"].get(phase, 0) - phase_stats["control"].get(phase, 0)
            for phase in ("waiting_only", "mixed", "streaming_only", "idle")
        },
        "same_last_finishing_request": max(a, key=lambda key: a[key][-1]) == max(b, key=lambda key: b[key][-1]),
        "paired_cohorts": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("formal_reader", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.job.resolve(strict=True), run_path(str(args.formal_reader))["formal"]),
                     indent=2, allow_nan=False))
