"""Compare individual cold-64K streams and timing before and after refill."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def client_intervals(streams, refill):
    events = defaultdict(lambda: [0, 0])
    for timing in streams.values():
        start, first, end = timing[0], timing[1], timing[-1]
        events[start][0] += 1
        events[first][0] -= 1
        events[first][1] += 1
        events[end][1] -= 1
    events[refill]
    names = ("waiting_only", "mixed", "streaming_only", "idle")
    bars = {part: dict.fromkeys(names, 0.0) for part in ("before_refill", "after_refill")}
    previous = min(events)
    waiting = streaming = 0
    for now, (waiting_delta, streaming_delta) in sorted(events.items()):
        part = "before_refill" if now <= refill else "after_refill"
        name = ("mixed" if waiting and streaming else "waiting_only" if waiting
                else "streaming_only" if streaming else "idle")
        bars[part][name] += now - previous
        waiting += waiting_delta
        streaming += streaming_delta
        previous = now
    assert waiting == streaming == 0
    return bars


def audit(root, tools):
    assert (root / "pair.exit").read_text().strip() == "0"
    accept = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    report, streams, predictions = {}, {}, {}
    for role in ("control", "candidate"):
        arm = root / role
        assert (arm / "formal.exit").read_text().strip() == "0"
        times = run_path(str(arm / "runtime/analyze_stream_timeline.py"))["load_times"]
        predictions[role] = {}
        streams[role], digest = formal(accept(arm), times, 65536, predictions[role])
        starts = sorted(row[0] for row in streams[role].values())
        report[role] = {"accepted_sha256": digest, "first_refill_s": starts[16] - starts[0],
                        "client_intervals_s": client_intervals(streams[role], starts[16]),
                        "fixed_answer_sha256": sha256((arm / "fixed-answer-65536.json").read_bytes()).hexdigest()}
    a, b = streams.values()
    assert a.keys() == b.keys() and len(a) == 32
    assert report["control"]["fixed_answer_sha256"] == report["candidate"]["fixed_answer_sha256"]
    first = [set(sorted(rows, key=lambda key: rows[key][0])[:16]) for rows in (a, b)]
    assert first[0] == first[1]
    control_tail, candidate_tail = (max(arm, key=lambda key: arm[key][-1]) for arm in (a, b))
    tails = {control_tail, candidate_tail}

    def post_first(times):
        return times[-1] - times[1]

    report["matched_requests"] = len(a)
    report["same_rendered_outputs"] = sum(predictions["control"][key] == predictions["candidate"][key] for key in a)
    report["median_post_first_delta_s"] = median(post_first(b[key]) - post_first(a[key]) for key in a)
    report["tail_requests"] = [{
        "input_sha256": key, "control_last": key == control_tail,
        "candidate_last": key == candidate_tail, "control_post_first_s": post_first(a[key]),
        "candidate_post_first_s": post_first(b[key]), "control_frames": len(a[key]) - 1,
        "candidate_frames": len(b[key]) - 1,
    } for key in sorted(tails)]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
