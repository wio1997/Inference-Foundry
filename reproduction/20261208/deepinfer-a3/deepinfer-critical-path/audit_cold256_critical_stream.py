"""Quantify the longest stream and its overlap with pending first tokens."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def merged_windows(windows):
    merged = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def main():
    database, receipt, reference = map(Path, sys.argv[1:])
    sys.path.insert(0, str(reference.resolve(strict=True)))
    from analyze_stream_timeline import load_times

    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        streams = [load_times(conn, identifier) for identifier, in conn.execute("SELECT id FROM numpy_store")]
    source = receipt.read_bytes()
    formal, = (p for p in json.loads(source)["phases"] if p["phase"] == "formal")
    assert (formal["input_tokens"], formal["valid_requests"], formal["peak_client_concurrency"],
            formal["output_tokens_per_request"]) == (262144, 32, 16, 1024)
    zero = min(stream[0] for stream in streams)
    actual = sorted((stream[0] - zero, stream[1] - zero, stream[-1] - zero) for stream in streams)
    expected = sorted((row["start"], row["first_token"], row["end"]) for row in formal["timestamps_s"])
    assert len(actual) == len(expected) == 32
    assert all(abs(a - b) < 1e-6 for pair in zip(actual, expected) for a, b in zip(*pair))
    longest = max(streams, key=lambda stream: stream[-1] - stream[1])
    first = min(stream[1] for stream in streams) - zero
    span = longest[-1] - longest[1]
    waiting = merged_windows((stream[0], stream[1]) for stream in streams if stream is not longest)
    gaps = [(start, end) for start, end in zip(longest[1:], longest[2:]) if end - start > 1]
    large_gap_total = sum(end - start for start, end in gaps)
    overlap = sum(max(0., min(end, right) - max(start, left))
                  for start, end in gaps for left, right in waiting)
    # Even ideal placement cannot finish the longest unchanged stream before
    # the first response in the run. This is conditional on both measurements.
    print(json.dumps({
        "database_sha256": hashlib.sha256(database.read_bytes()).hexdigest(),
        "accepted_receipt_sha256": hashlib.sha256(source).hexdigest(),
        "first_output_s": first,
        "critical_stream": {
            "start_s": longest[0] - zero, "first_token_s": longest[1] - zero, "end_s": longest[-1] - zero,
            "post_ttft_s": span, "observed_gaps_gt1_count": len(gaps),
            "observed_gaps_gt1_total_s": large_gap_total,
            "gap_overlap_other_request_waiting_first_token_s": overlap,
        },
        "optimistic_wall_if_first_output_and_stream_durations_unchanged_s": first + span,
        "scope": "受限复算。客户端事件用于判断共现，不将间隔归因给单算子。",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
