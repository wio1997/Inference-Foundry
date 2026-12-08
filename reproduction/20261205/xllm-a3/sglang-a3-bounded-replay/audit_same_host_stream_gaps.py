"""Compare retained AISBench stream intervals in two same-host SGLang runs."""

import argparse
import ast
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys


def read_phase(run, input_tokens, load_times):
    report = json.loads((run / "accepted_phases.json").read_bytes())
    phase, = (p for p in report["phase_checks"] if p["phase"] == "formal" and p["input_tokens"] == input_tokens)
    if (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) != (32, 1024, 16):
        raise ValueError("The formal request contract differs")
    if not phase["exact_actual_inputs_match_shared_dataset"] or phase["steady_activity"]["observed_activity"]:
        raise ValueError("The formal window lacks input identity or steady activity")
    details = (run / phase["details"]).resolve(strict=True)
    details.relative_to(run)
    checksum = hashlib.sha256()
    requests = []
    with ExitStack() as stack, details.open("rb") as source:
        databases = {}
        for line in source:
            checksum.update(line)
            if not line.strip():
                continue
            item = json.loads(line)
            if (item["success"], item["input_tokens"], item["output_tokens"]) != (True, input_tokens, 1024):
                raise ValueError("A raw request differs from the frozen scoring contract")
            db_dir = details.parent / "db_data"
            db = (db_dir / item["db_name"]).resolve(strict=True)
            db.relative_to(db_dir)
            if db not in databases:
                databases[db] = stack.enter_context(closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)))
            record = item["time_points"]
            record = ast.literal_eval(record) if isinstance(record, str) else record
            requests.append(load_times(databases[db], record["__db_ref__"]))
    if len(requests) != 32 or checksum.hexdigest() != phase["details_sha256"]:
        raise ValueError("Raw requests differ from the accepted details manifest")
    duration = max(times[-1] for times in requests) - min(times[0] for times in requests)
    if not math.isclose(duration, phase["duration_s"], abs_tol=0.001):
        raise ValueError("Raw SQLite duration differs from the accepted phase")
    return requests, duration, checksum.hexdigest()


def summarize(requests):
    events = defaultdict(Counter)
    for times in requests:
        events[times[0]]["waiting"] += 1
        events[times[1]]["waiting"] -= 1
        events[times[1]]["streaming"] += 1
        events[times[-1]]["streaming"] -= 1
    boundaries = sorted(events)
    active = Counter()
    states = []
    for time in boundaries:
        active.update(events[time])
        states.append((active["waiting"], active["streaming"]))
    samples = defaultdict(list)
    long_gaps = Counter()
    crossings = 0
    for times in requests:
        for begin, end in zip(times[1:], times[2:]):
            if end == begin:
                continue
            point = bisect_right(boundaries, (begin + end) / 2) - 1
            waiting, streaming = states[point]
            fanout = "1-4" if streaming <= 4 else "5-16"
            condition = "mixed" if waiting else "streaming_only"
            samples[(condition, fanout)].append(end - begin)
            crossings += bisect_right(boundaries, begin) != bisect_right(boundaries, math.nextafter(end, begin))
            if end - begin > 0.25:
                long_gaps[begin] += 1
                long_gaps[end] -= 1

    # Concurrent requests can observe the same stall. Count elapsed time once.
    long_gap_wall = Counter()
    events_all = sorted(set(boundaries) | long_gaps.keys())
    covering = 0
    for begin, end in zip(events_all, events_all[1:]):
        covering += long_gaps[begin]
        if covering:
            waiting, streaming = states[bisect_right(boundaries, begin) - 1]
            if streaming:
                long_gap_wall["mixed" if waiting else "streaming_only"] += end - begin

    def stats(gaps):
        ordered = sorted(gaps)
        return {
            "positive_intervals": len(ordered),
            "median_ms": statistics.median(ordered) * 1000,
            "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000,
            "p99_ms": ordered[math.ceil(0.99 * len(ordered)) - 1] * 1000,
            "intervals_gt_250ms": sum(v > 0.25 for v in ordered),
            "intervals_gt_1s": sum(v > 1 for v in ordered),
        }

    return {
        "phase_state_boundary_crossings": crossings,
        "wall_seconds_covered_by_any_interval_gt_250ms": dict(sorted(long_gap_wall.items())),
        "by_client_state_at_gap_midpoint": {
            condition + "/" + fanout: stats(gaps) for (condition, fanout), gaps in sorted(samples.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("fused", type=Path)
    parser.add_argument("--reference-tools", type=Path, required=True)
    parser.add_argument("--profiles", type=int, nargs="+", choices=(32768, 65536, 131072, 262144), default=(32768, 65536))
    parser.add_argument("--control-label", default="stock")
    parser.add_argument("--candidate-label", default="fused")
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_tools.resolve(strict=True)))
    from analyze_stream_timeline import load_times

    records = []
    for label, run in ((args.control_label, args.stock), (args.candidate_label, args.fused)):
        for input_tokens in args.profiles:
            requests, duration, digest = read_phase(run.resolve(strict=True), input_tokens, load_times)
            summary = summarize(requests)
            records.append({"variant": label, "input_tokens": input_tokens, "duration_s": duration,
                            "details_sha256": digest, **summary})
    print(json.dumps({
        "boundary": "Positive client stream intervals, grouped by client-visible in-flight state at each midpoint.",
        "limitations": "An interval can emit several tokens or include delivery delay. Client in-flight counts do not measure a device batch.",
        "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
