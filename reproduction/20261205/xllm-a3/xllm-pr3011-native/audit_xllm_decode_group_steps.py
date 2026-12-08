"""Summarize full 16-rank Decode observations in the client streaming window."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median, quantiles


EVENT = re.compile(
    r"TASK18_DECODE_ROUTE step=(\d+) phase=(\S+) route=(\S+) reason=(\S+) "
    r"rows=(\d+) padded_rows=(\d+) start_ns=(\d+) end_ns=(\d+)"
)


def duration_union(intervals):
    total = 0.0
    right = float("-inf")
    for lo, hi in sorted(intervals):
        if hi > right:
            total += hi - max(lo, right)
            right = hi
    return total


def audit(run, receipt):
    source = receipt.read_bytes()
    routes = json.loads(source)
    formal = (run / "aisbench/formal_131072_validated.json").read_bytes()
    if sha256(formal).hexdigest() != routes["formal_client_receipt_sha256"]:
        raise ValueError("The client clock does not match the route receipt")
    origin = round(json.loads(formal)["timing"]["SQLite_first_request_wall"] * 1e9)
    windows = routes["pure_client_windows_s"]
    starts = [lo for lo, _ in windows]
    steps = defaultdict(dict)
    for rank in range(16):
        log = run / f"rank-{rank}.log"
        raw = log.read_bytes()
        if sha256(raw).hexdigest() != routes["ranks"][str(rank)]["rank_log_sha256"]:
            raise ValueError(f"Route source changed for rank {rank}")
        for step, phase, route, reason, rows, _padded, lo, hi in EVENT.findall(raw.decode(errors="replace")):
            if rank in steps[int(step)]:
                raise ValueError(f"Duplicate step {step} on rank {rank}")
            steps[int(step)][rank] = (phase, route, reason, int(rows), int(lo), int(hi))

    counts = defaultdict(Counter)
    envelopes = defaultdict(list)
    excluded = Counter()
    for ranks in steps.values():
        if len(ranks) != 16:
            excluded["incomplete_ranks"] += 1
            continue
        members = list(ranks.values())
        lo = (min(row[4] for row in members) - origin) / 1e9
        hi = (max(row[5] for row in members) - origin) / 1e9
        i = bisect_right(starts, lo) - 1
        if i < 0 or hi > windows[i][1]:
            excluded["outside_one_pure_client_window"] += 1
            continue
        labels = {(phase, route, reason) for phase, route, reason, _rows, _lo, _hi in members}
        if len(labels) != 1 or next(iter(labels))[0] != "decode":
            excluded["not_uniform_decode"] += 1
            continue
        _, route, reason = next(iter(labels))
        key = f"{route}/{reason}"
        counts[key][max(row[3] for row in members)] += 1
        envelopes[key].append((lo, hi))
    if not counts:
        raise ValueError("No matching full-group Decode samples")
    results = {}
    for key, intervals in envelopes.items():
        ms = [(hi - lo) * 1000 for lo, hi in intervals]
        results[key] = {
            "full_steps": len(intervals),
            "steps_by_max_local_rows": dict(sorted(counts[key].items())),
            "host_envelope_median_ms": median(ms),
            "host_envelope_p95_ms": quantiles(ms, n=100, method="inclusive")[94] if len(ms) > 1 else ms[0],
            "host_envelope_union_s": duration_union(intervals),
        }
    return {
        "scope": "Full 16-rank steps sharing a route in one accepted client streaming-only window.",
        "boundary": "A host envelope spans the first rank's call start to the last rank's call return. It is not a device interval or a directly removable duration. Routes are unioned separately.",
        "route_receipt_sha256": sha256(source).hexdigest(),
        "pure_client_wall_s": routes["pure_client_wall_s"],
        "routes": results,
        "excluded": dict(excluded),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("route_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.route_receipt), indent=2))
