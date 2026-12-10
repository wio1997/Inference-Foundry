"""Attribute paired client time to waiting, mixed, and streaming phases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def phases(streams):
    events = defaultdict(lambda: [0, 0])
    for times in streams.values():
        events[times[0]][0] += 1
        events[times[1]][0] -= 1
        events[times[1]][1] += 1
        events[times[-1]][1] -= 1
    wait = stream = 0
    last = min(events)
    measured = Counter(waiting_only=0.0, mixed=0.0, streaming_only=0.0, idle=0.0)
    for time, (waiting_delta, streaming_delta) in sorted(events.items()):
        label = ("mixed" if wait and stream else "waiting_only" if wait
                 else "streaming_only" if stream else "idle")
        measured[label] += time - last
        wait += waiting_delta
        stream += streaming_delta
        last = time
    assert wait == stream == 0
    return dict(measured)


def compare(baseline, candidate, stream_tools, timeline, profiles):
    formal = run_path(str(stream_tools))["formal"]
    load = run_path(str(timeline))["load_times"]
    reports = []
    for length in profiles:
        a, ah = formal(baseline, load, length)
        b, bh = formal(candidate, load, length)
        assert a.keys() == b.keys() and len(a) == 32
        first_wave = set(sorted(a, key=lambda key: a[key][0])[:16])
        first_wave &= set(sorted(b, key=lambda key: b[key][0])[:16])
        pa, pb = phases(a), phases(b)
        reports.append({
            "input_tokens": length,
            "same_frozen_inputs": len(a),
            "same_initial_wave_count": len(first_wave),
            "vllm_032_receipt_sha256": ah,
            "vllm_034_receipt_sha256": bh,
            "vllm_032_client_phase_s": pa,
            "vllm_034_client_phase_s": pb,
            "phase_delta_s": {name: pb[name] - pa[name] for name in pa},
            "wall_delta_s": sum(pb.values()) - sum(pa.values()),
            "paired_first_token_median_delta_s": median(
                (b[key][1] - b[key][0]) - (a[key][1] - a[key][0]) for key in first_wave
            ) if first_wave else None,
            "paired_post_first_median_delta_s": median(
                (b[key][-1] - b[key][1]) - (a[key][-1] - a[key][1]) for key in a
            ),
        })
    return {"profiles": reports, "scope": "Same 910C host and serving flags. Phases represent concurrent client activity, not operator wall times."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "stream_tools", "timeline"):
        parser.add_argument(field, type=Path)
    parser.add_argument("profiles", type=int, nargs="+")
    cfg = parser.parse_args()
    print(json.dumps(compare(**vars(cfg)), indent=2))
