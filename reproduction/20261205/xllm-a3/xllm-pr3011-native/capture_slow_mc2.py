"""Read an incomplete 256K AISBench phase and bound its final throughput."""

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path


def to_wall_start(first, anchor, phase_start, observed):
    if phase_start <= first <= observed:
        return first
    start = first + anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    if not phase_start <= start <= observed:
        raise ValueError("Retained request start is outside the formal phase wall interval")
    return start


def inspect(run, tools, reference_tps, observed):
    sys.path.insert(0, str(tools))
    from analyze_stream_timeline import load_times

    result_dir = run / "aisbench/formal_262144"
    partial, = result_dir.glob("**/tmp/tmp*.jsonl")
    data = partial.read_bytes()
    records = [json.loads(row) for row in data.splitlines() if row.strip()]
    if not 0 < len(records) < 32:
        raise ValueError("The retained request set is no longer partial")
    if not all((r["success"], r["input_tokens"], r["output_tokens"]) == (True, 262144, 1024) for r in records):
        raise ValueError("A retained result differs from the fixed workload")
    first = []
    db_name, = {row["db_name"] for row in records}
    db = partial.parent / ("tmp_" + db_name)
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as conn:
        for record in records:
            first.append(load_times(conn, record["time_points"]["__db_ref__"])[0])
    clock = run / "aisbench/clock_anchor.json"
    anchor = json.loads(clock.read_bytes())
    phases = [json.loads(line) for line in (run / "aisbench/phase_boundaries.jsonl").read_bytes().splitlines()]
    starts = [x["wall_epoch_seconds"] for x in phases
              if (x["stage"], x["phase"], x["input_tokens"]) == ("before_CLI", "formal", 262144)]
    phase_start, = starts
    wall_start = min(to_wall_start(start, anchor, phase_start, observed) for start in first)
    elapsed = observed - wall_start
    if elapsed <= 0:
        raise ValueError("Retained client time is invalid")
    bound = 32 * 1024 / elapsed
    if bound >= reference_tps:
        raise ValueError("The documented throughput comparison is still attainable")
    return {
        "scope": "Upper bound from a partial capture. The earliest retained request may follow the actual first request.",
        "observed_at_epoch_s": observed,
        "earliest_retained_client_wall_s": wall_start,
        "formal_cli_wall_start": phase_start,
        "completed_exact_requests": len(records),
        "requested_requests": 32,
        "output_tokens_per_request": 1024,
        "elapsed_lower_bound_s": elapsed,
        "final_output_tps_upper_bound": bound,
        "same_host_vllm_output_tps": reference_tps,
        "partial_jsonl_sha256": hashlib.sha256(data).hexdigest(),
        "partial_sqlite_sha256": hashlib.sha256(db.read_bytes()).hexdigest(),
        "clock_anchor_sha256": hashlib.sha256(clock.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    observed = float(sys.argv[4]) if len(sys.argv) == 5 else time.time()
    print(json.dumps(inspect(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True),
                             float(sys.argv[3]), observed), indent=2))
