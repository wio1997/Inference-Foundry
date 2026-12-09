"""Compare cold 64K stream tails after matching actual AISBench input payloads."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from audit_cann93_cold32_stream_tail import formal, stream_stats


def compare(first_path, second_path, timeline_directory):
    sys.path.insert(0, str(timeline_directory.resolve(strict=True)))
    from analyze_stream_timeline import load_times

    first, first_sha = formal(first_path, load_times, 65536)
    second, second_sha = formal(second_path, load_times, 65536)
    if first.keys() != second.keys():
        raise ValueError("Matched request inputs differ between intervals")
    arms = {"interval1": first, "interval2": second}
    origins = {label: min(request[0] for request in arm.values()) for label, arm in arms.items()}
    tails = {}
    for label, arm in arms.items():
        identity = max(arm, key=lambda key: arm[key][-1])
        tails[label + "_last"] = {
            "input_sha256": identity,
            "paired_stats": {
                name: stream_stats(streams[identity], origins[name]) for name, streams in arms.items()
            },
        }
    deltas = [
        (second[key][-1] - second[key][1]) - (first[key][-1] - first[key][1]) for key in first
    ]
    return {
        "accepted_sha256": {"interval1": first_sha, "interval2": second_sha},
        "matching_inputs": len(deltas),
        "post_first_s_delta_interval2_minus_1": {
            "median": median(deltas),
            "min": min(deltas),
            "max": max(deltas),
            "faster": sum(delta < 0 for delta in deltas),
        },
        "tails": tails,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interval1_accepted", type=Path)
    parser.add_argument("interval2_accepted", type=Path)
    parser.add_argument("timeline_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.interval1_accepted, args.interval2_accepted, args.timeline_directory), indent=2))
