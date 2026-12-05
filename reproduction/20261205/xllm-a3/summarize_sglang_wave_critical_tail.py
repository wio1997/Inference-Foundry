#!/usr/bin/env python3
"""Associate one diagnostic client's completion tail with actual DP routing."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def summarize(run):
    wave_raw = (run / "client/wave.json").read_bytes()
    routes_raw = (run / "events/refill-route.jsonl").read_bytes()
    wave = json.loads(wave_raw)
    rows = wave["requests"]
    if wave["concurrency"] != 16 or {row["slot"] for row in rows} != set(range(32)) or len(rows) != 32:
        raise ValueError("Expected the fixed 32-request C16 diagnostic")
    requests = {row["rid"]: row for row in rows}
    if len(requests) != len(rows):
        raise ValueError("Expected one request ID per slot")

    routes = defaultdict(list)
    for route in (json.loads(line) for line in routes_raw.splitlines()):
        rid = route["rid"]
        if rid in requests:
            routes[rid].append(route["selected"])

    baseline_ns = min(row["start_ns"] for row in rows)
    assigned = []
    for rid, row in requests.items():
        dp_rank, = routes[rid]
        if type(dp_rank) is not int or dp_rank not in range(4):
            raise ValueError("Expected an explicit assignment to an attention-DP rank")
        if (row["input_tokens"], row["output_tokens"]) != (262144, 1024):
            raise ValueError("A completed request differs from the frozen workload")
        start, first, end = (row[key] for key in ("start_ns", "first_content_ns", "end_ns"))
        if not all(type(value) is int for value in (start, first, end)) or not 0 <= start <= first < end:
            raise ValueError("A completed request has invalid client timing boundaries")
        assigned.append({
            "slot": row["slot"],
            "dp_rank": dp_rank,
            "client_started_s": (start - baseline_ns) / 1e9,
            "time_to_first_content_s": (first - start) / 1e9,
            "first_content_to_client_end_s": (end - first) / 1e9,
            "client_ended_s": (end - baseline_ns) / 1e9,
        })
    tail = sorted(assigned, key=lambda row: (-row["client_ended_s"], row["slot"]))
    return {
        "workload_sha256": wave["data_sha256"],
        "wave_sha256": hashlib.sha256(wave_raw).hexdigest(),
        "route_log_sha256": hashlib.sha256(routes_raw).hexdigest(),
        "explicit_rid_route_joins": len(assigned),
        "last_four_client_completions": tail[:4],
        "dp_summary": {
            rank: {
                "requests": sum(row["dp_rank"] == rank for row in assigned),
                "last_client_completion_s": next(row["client_ended_s"] for row in tail if row["dp_rank"] == rank),
            }
            for rank in sorted({row["dp_rank"] for row in assigned})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))


if __name__ == "__main__":
    main()
