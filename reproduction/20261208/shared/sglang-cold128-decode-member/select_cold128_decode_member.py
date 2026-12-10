"""Select a frozen request covering the highest-concurrency pure Decode interval."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILE = 131072
ACCEPTED = "6b0f38e37d426c7d062faed8ef7fd7a72c38c438d0dd6b36adaa0664cc97f201"


def select(accepted, timeline, stream_tools):
    read = run_path(str(stream_tools))["formal"]
    load_times = run_path(str(timeline))["load_times"]
    streams, receipt = read(accepted, load_times, PROFILE)
    assert receipt == ACCEPTED and len(streams) == 32
    events = defaultdict(lambda: {"wait": 0, "add": set(), "drop": set()})
    for key, points in streams.items():
        start, first, end = points[0], points[1], points[-1]
        assert start < first < end
        events[start]["wait"] += 1
        events[first]["wait"] -= 1
        events[first]["add"].add(key)
        events[end]["drop"].add(key)
    live = set()
    waiting = 0
    origin = previous = min(events)
    spans = defaultdict(float)
    longest = (0.0, 0.0, 0.0, 0, set())
    for time, event in sorted(events.items()):
        if waiting == 0 and 13 <= len(live) <= 16:
            elapsed = time - previous
            for key in live:
                spans[key] += elapsed
            if elapsed > longest[0]:
                longest = (elapsed, previous - origin, time - origin, len(live), live.copy())
        live.update(event["add"])
        live.difference_update(event["drop"])
        waiting += event["wait"]
        previous = time
    assert waiting == 0 and not live and longest[0] > 0
    chosen = max(sorted(longest[4]), key=lambda key: (spans[key], streams[key][-1] - streams[key][1]))
    ordered = sorted(streams, key=lambda key: streams[key][0])
    hold = streams[chosen]
    details = json.loads(accepted.read_bytes())
    phase = next(row for row in details["phase_checks"]
                 if row["phase"] == "warmup" and row["input_tokens"] == PROFILE)
    raw = (accepted.parent / phase["details"]).read_bytes()
    assert sha256(raw).hexdigest() == phase["details_sha256"]
    warmup = {sha256(json.dumps(json.loads(row)["input"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
              for row in raw.splitlines() if row.strip()}
    assert len(warmup) == 16 and chosen not in warmup
    return {
        "scope": "以现有冷 128K 保留的客户端时间点选定一个请求，实际调度与设备采样将在诊断时核对。",
        "target_request_id": "task18-cold128-occupied-decode-01",
        "input_sha256": chosen, "input_tokens": PROFILE, "measurement_receipt_sha256": receipt,
        "request_submission_index": ordered.index(chosen), "first_wave": chosen in ordered[:16],
        "request_start_s": hold[0] - origin, "request_first_s": hold[1] - origin,
        "request_end_s": hold[-1] - origin, "target_pure_streaming_13_to_16_s": spans[chosen],
        "longest_pure_streaming_band": {
            "start_s": longest[1], "end_s": longest[2], "active_requests": longest[3],
        },
        "warmup_identity_matches": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "timeline", "stream_tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(select(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
