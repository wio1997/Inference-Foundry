"""Select a frozen initial request that was live across a long mixed gap."""

import argparse
import json
from pathlib import Path
from runpy import run_path


PROFILE = 131072
ACCEPTED = "d12619dd84ebb7c6698d9181bbf905f7be1389aae9b590f99a4fed05b366d9f2"


def select(receipt, formal, timeline):
    streams, digest = formal(receipt, timeline, PROFILE)
    assert digest == ACCEPTED and len(streams) == 32
    initial = sorted(streams, key=lambda key: streams[key][0])[:16]
    origin = min(row[0] for row in streams.values())
    initial_end = max(streams[key][1] for key in initial)
    timestamps = sorted({t for row in streams.values() for t in row[1:] if t <= initial_end})
    gaps = []
    for start, end in zip(timestamps, timestamps[1:]):
        waiting = [key for key in initial if streams[key][0] <= start < streams[key][1] and end <= streams[key][1]]
        active = [key for key in initial if streams[key][1] < start and end <= streams[key][-1]
                  and sum(t <= start for t in streams[key][1:]) >= 16]
        if waiting and active:
            gaps.append((end-start, start, end, waiting, active))
    length, start, end, waiting, active = max(gaps, key=lambda row: row[0])
    target = max(active, key=lambda key: (streams[key][1], key))
    return {
        "scope": "Scored client-clock interval while an initial request streamed and another still "
                 "waited for first token. The replay captures a following native Prefill batch, "
                 "whose relationship to the diagnostic window must be checked after collection.",
        "target_request_id": "cold128-first-wave-following-prefill",
        "input_sha256": target,
        "input_tokens": PROFILE,
        "target_is_in_initial_wave": True,
        "measurement_receipt_sha256": digest,
        "gap_from_client_start": start - origin,
        "gap_total_seconds": length,
        "gap_mixed_seconds": length,
        "initial_requests_waiting_for_first": len(waiting),
        "eligible_active_initial_requests": len(active),
        "target_first_token_from_client_start_s": streams[target][1] - origin,
        "last_initial_first_token_from_client_start_s": initial_end - origin,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "formal_reader", "timeline_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(select(args.receipt, run_path(str(args.formal_reader))["formal"],
                            run_path(str(args.timeline_reader))["load_times"]), indent=2))
