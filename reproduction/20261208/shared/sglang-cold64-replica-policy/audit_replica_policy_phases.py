"""Match retained requests and locate the replica policy's paired wall-time change."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def occupancy(streams, refill):
    events = defaultdict(lambda: [0, 0])
    for times in streams.values():
        start, first, end = times[0], times[1], times[-1]
        events[start][0] += 1
        events[first][0] -= 1
        events[first][1] += 1
        events[end][1] -= 1
    events[refill]
    phases = ("waiting_only", "mixed", "streaming_only", "idle")
    halves = {name: dict.fromkeys(phases, 0.0) for name in ("before_refill", "after_refill")}
    waiting = streaming = 0
    previous = min(events)
    for now, (waiting_delta, streaming_delta) in sorted(events.items()):
        if waiting:
            phase = "mixed" if streaming else "waiting_only"
        else:
            phase = "streaming_only" if streaming else "idle"
        halves["before_refill" if now <= refill else "after_refill"][phase] += now - previous
        waiting += waiting_delta
        streaming += streaming_delta
        previous = now
    if waiting or streaming:
        raise ValueError("Unbalanced client occupancy events")
    return halves


def common_prefix(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return min(len(a), len(b))


def request_delta(a, b, same, prefix, key):
    first_a, first_b = a[1] - a[0], b[1] - b[0]
    post_a, post_b = a[-1] - a[1], b[-1] - b[1]
    return {"input_sha256": key, "same_rendered_output": same, "common_prefix_characters": prefix,
            "ttft_delta_s": first_b - first_a, "post_first_delta_s": post_b - post_a,
            "control_post_first_s": post_a, "candidate_post_first_s": post_b}


def summarize(requests):
    return {"count": len(requests),
            "same_rendered_outputs": sum(row["same_rendered_output"] for row in requests),
            "common_prefix_characters_median": median(row["common_prefix_characters"] for row in requests),
            "ttft_delta_s_median": median(row["ttft_delta_s"] for row in requests),
            "post_first_delta_s_median": median(row["post_first_delta_s"] for row in requests),
            "post_first_slower_count": sum(row["post_first_delta_s"] > 0 for row in requests)}


def read_arm(stage, tools):
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    output = {}
    streams, digest = reader(accepted, load_times, 65536, output)
    if output.keys() != streams.keys() or any(not isinstance(text, str) for text in output.values()):
        raise ValueError("Expected rendered text for each retained request")
    ordered = sorted(streams, key=lambda key: streams[key][0])
    origin, refill = streams[ordered[0]][0], streams[ordered[16]][0]
    return streams, output, set(ordered[:16]), {"receipt_sha256": digest, "refill_s": refill - origin,
                                               "client_phase_seconds": occupancy(streams, refill)}


def audit(job, tools):
    paired = json.loads((job / "paired.json").read_bytes())
    stages = [Path((job / f"{arm}.path").read_text().strip()).resolve(strict=True)
              for arm in ("control", "candidate")]
    for stage in stages:
        stage.relative_to(job)
    control, a_text, a_first, a = read_arm(stages[0], tools)
    candidate, b_text, b_first, b = read_arm(stages[1], tools)
    if (control.keys() != candidate.keys() or a_first != b_first or len(control) != 32
            or a["receipt_sha256"] != paired["control"]["accepted_sha256"]
            or b["receipt_sha256"] != paired["candidate"]["accepted_sha256"]):
        raise ValueError("Request identity differs from the qualified comparison")
    rows = {key: request_delta(control[key], candidate[key], a_text[key] == b_text[key],
                               common_prefix(a_text[key], b_text[key]), key) for key in control}
    by_wave = {"initial_16": summarize([rows[key] for key in a_first]),
               "refill_16": summarize([rows[key] for key in control.keys() - a_first])}
    return {"scope": "Equal frozen request IDs, same-host controls and client-side timeline. Rendered-prefix "
                     "agreement is in characters, not token identity or device timing.",
            "control": a, "candidate": b, "matched_requests": len(rows), "by_wave": by_wave,
            "candidate_minus_control_phase_seconds": {
                half: {phase: b["client_phase_seconds"][half][phase] - seconds
                       for phase, seconds in phases.items()}
                for half, phases in a["client_phase_seconds"].items()},
            "same_tail_request": max(control, key=lambda key: control[key][-1]) ==
                                 max(candidate, key=lambda key: candidate[key][-1]),
            "slowest_candidate_requests": [rows[key] for key in sorted(candidate, key=lambda x: -candidate[x][-1])[:4]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("job", "tools"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
