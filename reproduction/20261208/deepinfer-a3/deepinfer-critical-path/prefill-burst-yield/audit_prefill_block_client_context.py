"""Join the observed DeepInfer Prefill-only timer window to its client streams."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

PROFILE = 262144


def inside_window(streams, begin, end):
    events = defaultdict(lambda: [0, 0])
    state = [0, 0]
    for row in streams:
        for index, (left, right) in enumerate(((row[0], row[1]), (row[1], row[-1]))):
            if left <= begin < right:
                state[index] += 1
            if begin < left < end:
                events[left][index] += 1
            if begin < right < end:
                events[right][index] -= 1
    events[end]
    categories = (("idle", "stream_only"), ("waiting_only", "mixed"))
    totals = {name: 0.0 for group in categories for name in group}
    previous = begin
    first_state = state.copy()
    for now, change in sorted(events.items()):
        totals[categories[state[0] > 0][state[1] > 0]] += now - previous
        previous = now
        state = [x + y for x, y in zip(state, change)]
    if abs(sum(totals.values()) - (end - begin)) > 1e-6:
        raise ValueError("Client intervals do not cover the selected window")
    all_stream_frames = sorted({t for row in streams for t in row[1:] if begin < t < end})
    edges = [begin, *all_stream_frames, end]
    longest_silence = max((right - left, left, right) for left, right in zip(edges, edges[1:]))
    return {"seconds_by_client_state": totals,
            "start_state": {"waiting_for_first": first_state[0], "producing": first_state[1]},
            "observed_client_frames_inside": len(all_stream_frames),
            "first_tokens_inside": sum(begin < row[1] < end for row in streams),
            "last_tokens_inside": sum(begin < row[-1] < end for row in streams),
            "largest_frame_free_subinterval_seconds": longest_silence[0]}


def audit(run, timer_window, stream_tools, timeline):
    scope_raw = timer_window.read_bytes()
    scope = json.loads(scope_raw)
    if any(x["cpu"]["engine_step:prefill"]["calls"] != 100 or "engine_step:decode" in x["cpu"]
           for x in scope["samples"]):
        raise ValueError("Expected the measured 100-step Prefill-only window")
    p = run / "aisbench"
    raw = (p / f"formal_{PROFILE}_validated.json").read_bytes()
    if sha256(raw).hexdigest() != scope["formal_receipt_sha256"]:
        raise ValueError("The timer window and client formal run do not match")
    native = json.loads(raw)
    read = run_path(str(stream_tools))["read_streams"]
    load = run_path(str(timeline))["load_times"]
    client = list(read(p, native["request"], load).values())
    lower, upper = scope["window_s"]
    origin = min(row[0] for row in client)
    # The retained scheduler samples have second-resolution timestamps. Keep
    # a one-second margin at both edges before comparing the client timeline.
    result = inside_window(client, origin + lower + 1, origin + upper - 1)
    return {"scope": "Conservative interior of one same-host pure-prefill timer period. Client output frames can contain multiple tokens.",
            "prefill_period_sha256": sha256(scope_raw).hexdigest(),
            "formal_sha256": sha256(raw).hexdigest(),
            "client_window_seconds_from_first_submit": [lower + 1, upper - 1], **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "timer_window", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
