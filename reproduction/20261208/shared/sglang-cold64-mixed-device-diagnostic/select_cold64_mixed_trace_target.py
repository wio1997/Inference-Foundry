"""Select a frozen cold-64K input spanning the longest measured mixed gap."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


ACCEPTED = "1c0b94fea90850c2881669a1b9c16b5d171eba4333182b6bbb90fcd1950598cb"
TARGET_ID = "cold64-owner-gap-target-01"


def select(accepted, prior_audit, formal_reader, timeline_reader):
    formal = run_path(str(formal_reader))["formal"]
    load_times = run_path(str(timeline_reader))["load_times"]
    streams, digest = formal(accepted, load_times, 65536)
    audit_bytes = prior_audit.read_bytes()
    audit = json.loads(audit_bytes)
    assert audit["input_tokens"] == 65536
    assert digest == ACCEPTED == audit["owner_counts"]["accepted_receipt_sha256"]
    origin = min(v[0] for v in streams.values())
    first_wave = set(sorted(streams, key=lambda key:streams[key][0])[:16])
    gap = next(row for row in audit["owner_counts"]["largest_global_gaps"] if row["mixed_seconds"] > 0)
    begin, end = (origin + gap[name] for name in ("from_seconds", "to_seconds"))
    candidates = {key for key, r in streams.items() if r[1] <= begin and end <= r[-1]}
    assert len(candidates) == gap["streaming"]

    def frame_distance(key):
        events = streams[key][1:]
        return (begin - max(t for t in events if t <= begin)) + (min(t for t in events if t >= end) - end)

    target = min(candidates, key=lambda key:(key not in first_wave, frame_distance(key), key))
    return {
        "scope":"Original cold 64K scored client window. This marker identifies a real input for a follow-up trace; the merged client gap is not a device-step duration.",
        "target_request_id":TARGET_ID, "input_sha256":target, "input_tokens":65536,
        "target_is_in_initial_wave":target in first_wave, "measurement_receipt_sha256":digest,
        "prior_gap_audit_sha256":sha256(audit_bytes).hexdigest(),
        "gap_from_client_start":gap["from_seconds"], "gap_total_seconds":end-begin,
        "gap_mixed_seconds":gap["mixed_seconds"], "producing_streams_spanning_gap":len(candidates),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted","prior_audit","formal_reader","timeline_reader"):
        parser.add_argument(name,type=Path)
    print(json.dumps(select(**vars(parser.parse_args())),indent=2))
