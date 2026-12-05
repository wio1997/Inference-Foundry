#!/usr/bin/env python3
"""Compare rendered-output fingerprints from matching TASK-18 diagnostic waves."""

import argparse
import hashlib
import json
from pathlib import Path
import re


DIGEST = re.compile(r"[0-9a-f]{64}")
CHANNELS = ("content", "reasoning")


def checked_wave(path):
    raw = path.read_bytes()
    wave = json.loads(raw)
    data_sha = wave["data_sha256"]
    if not isinstance(data_sha, str) or DIGEST.fullmatch(data_sha) is None:
        raise ValueError(f"{path.name} is missing the frozen input fingerprint")
    rows = wave["requests"]
    by_slot = {row["slot"]: row for row in rows}
    if wave["concurrency"] != 16 or len(rows) != 32 or set(by_slot) != set(range(32)):
        raise ValueError(f"{path.name} does not cover the 32-request C16 diagnostic")

    intervals = []
    for row in rows:
        if (row["input_tokens"], row["output_tokens"]) != (262144, 1024):
            raise ValueError(f"{path.name} has a different token contract")
        digests = row["rendered_output_sha256"]
        if (set(digests) != set(CHANNELS)
                or any(not isinstance(value, str) or DIGEST.fullmatch(value) is None for value in digests.values())):
            raise ValueError(f"{path.name} has an invalid rendered-output digest")
        begin, first, end = (row[name] for name in ("start_ns", "first_content_ns", "end_ns"))
        if not all(type(value) is int for value in (begin, first, end)) or not 0 <= begin <= first < end:
            raise ValueError(f"{path.name} has an invalid client time interval")
        intervals.extend(((begin, 1), (end, -1)))
    active = peak = 0
    for _, change in sorted(intervals):
        active += change
        peak = max(peak, active)
    if peak != 16:
        raise ValueError(f"{path.name} did not reach the configured concurrency")
    return data_sha, hashlib.sha256(raw).hexdigest(), by_slot


def compare(baseline, candidate):
    base_input, base_sha, base_rows = checked_wave(baseline)
    other_input, other_sha, other_rows = checked_wave(candidate)
    if base_input != other_input:
        raise ValueError("The waves were sent different frozen inputs")

    channel_mismatches = {
        channel: [slot for slot in range(32)
                  if base_rows[slot]["rendered_output_sha256"][channel]
                  != other_rows[slot]["rendered_output_sha256"][channel]]
        for channel in CHANNELS
    }
    any_mismatch = sorted(set().union(*channel_mismatches.values()))
    return {
        "input_sha256": base_input,
        "baseline_wave_sha256": base_sha,
        "candidate_wave_sha256": other_sha,
        "paired_requests": 32,
        "identical_rendered_output_pairs": 32 - len(any_mismatch),
        "mismatched_slots_by_channel": channel_mismatches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))


if __name__ == "__main__":
    main()
