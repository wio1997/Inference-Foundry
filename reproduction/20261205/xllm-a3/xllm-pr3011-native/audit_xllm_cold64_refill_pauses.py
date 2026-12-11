"""Align long cold-64K client streaming gaps with native rank-0 eager batch markers."""

import argparse
from ast import literal_eval
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


EAGER = re.compile(r"^I(\d{8} \d\d:\d\d:\d\d\.\d+) .*TASK18_A3_EAGER_RECEIVE "
                   r"limits=(\([\d, ]+\)) raw_rows=(\([\d, ]+\))")


def audit(run, reader, timeline, utc_offset):
    source = run / "aisbench/formal_65536_validated.json"
    raw = source.read_bytes()
    document = json.loads(raw)
    assert document["steady_activity_passed"] and document["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    assert document["timing"]["SQLite_contained_by_CLI_wall"]
    streams = run_path(str(reader))["read_streams"](source.parent, document["request"],
                                                    run_path(str(timeline))["load_times"])
    assert len(streams) == 32
    rows = list(streams.values())
    arrivals = sorted(values[0] for values in rows)
    origin, refill = arrivals[0], arrivals[16]
    wall = document["timing"]["SQLite_first_request_wall"]
    frames = sorted({time for row in rows for time in row[1:-1]})
    pauses = [(first, last) for first, last in zip(frames, frames[1:]) if first >= refill and last - first >= 1]
    clock = timezone(timedelta(hours=utc_offset))
    server = (run / "rank-0.log").read_bytes()
    observed = []
    for line in server.decode(errors="replace").splitlines():
        marker = EAGER.match(line)
        if marker:
            stamp, limits, counts = marker.groups()
            absolute = datetime.strptime(stamp, "%Y%m%d %H:%M:%S.%f").replace(tzinfo=clock).timestamp()
            observed.append({"offset_s": absolute - wall, "limits": literal_eval(limits),
                             "raw_dp_rows": literal_eval(counts)})
    samples = []
    for begin, end in sorted(pauses, key=lambda gap: gap[1] - gap[0], reverse=True)[:8]:
        a, b = begin - origin, end - origin
        earlier = [item for item in observed if item["offset_s"] < a]
        later = [item for item in observed if item["offset_s"] > b]
        inside = [item for item in observed if a <= item["offset_s"] <= b]
        samples.append({"from_s": a, "to_s": b, "duration_s": b - a,
                        "waiting_at_start": sum(row[0] <= begin < row[1] for row in rows),
                        "streaming_at_start": sum(row[1] <= begin < row[-1] for row in rows),
                        "eager_markers_during_gap": len(inside),
                        "eager_marker_before": earlier[-1] if earlier else None,
                        "eager_marker_after": later[0] if later else None})
    return {"scope": "Merged client SSE frame gaps and server eager marker timestamps. Markers identify observed batches, not operator duration.",
            "accepted_sha256": sha256(raw).hexdigest(), "rank0_log_sha256": sha256(server).hexdigest(),
            "first_refill_s": refill - origin, "largest_after_refill_client_gaps": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "reader", "timeline"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--utc-offset", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
