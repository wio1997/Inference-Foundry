"""Join the formal client window to retained DeepInfer Prefill timer samples."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

LOG = re.compile(
    r"\[INFO (\d\d-\d\d \d\d:\d\d:\d\d) stats_logger\.py:\d+\] "
    r"RANK (\d+), GPU \d+, step (\d+), \[(cpu|cuda)\] \((.*)\)"
)
TIMERS = {
    "cpu": ("engine_step:prefill", "engine_step:decode", "run_workers"),
    "cuda": ("device_forward", "mlp", "attn-layer-18", "prefill_core_attn"),
}
RANKS = (0, 4, 8, 12)


def timer_fields(payload, timer_names):
    result = {}
    for name in timer_names:
        match = re.search(
            re.escape(name) + r" cur([\d.]+)ms/mean([\d.]+)ms/max([\d.]+)ms/(\d+)calls", payload
        )
        if match:
            current, mean, maximum, count = match.groups()
            result[name] = {"current_ms": float(current), "mean_ms": float(mean),
                            "max_ms": float(maximum), "calls": int(count)}
    return result


def formal_samples(log_path, wall_start, wall_end):
    year = datetime.fromtimestamp(wall_start, timezone.utc).year
    result = {}
    with log_path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            match = LOG.search(line)
            if not match:
                continue
            stamp, rank, step, kind, payload = match.groups()
            rank, step = int(rank), int(step)
            if rank not in RANKS:
                continue
            utc = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            if not wall_start <= utc.timestamp() <= wall_end:
                continue
            at = utc.timestamp() - wall_start
            row = result.setdefault((step, rank), {"seconds_from_client_start": at, "rank": rank, "step": step})
            if abs(at - row["seconds_from_client_start"]) > 1:
                raise ValueError("CPU and device log entries disagree on sample time")
            row[kind] = timer_fields(payload, TIMERS[kind])
    return [row for row in result.values() if "cpu" in row and "cuda" in row]


def initial_first_token_clusters(requests):
    wave = sorted(requests, key=lambda row: row[0])[:16]
    zero = wave[0][0]
    groups = []
    for first in sorted(row[1] - zero for row in wave):
        if groups and first - groups[-1][-1] <= 0.05:
            groups[-1].append(first)
        else:
            groups.append([first])
    return [
        {"count": len(g), "first_seconds": g[0], "last_seconds": g[-1]}
        for g in groups
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("validated", type=Path)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("details", type=Path)
    parser.add_argument("replay_tools", type=Path)
    parser.add_argument("stream_tools", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.replay_tools.resolve(strict=True)), str(args.stream_tools.resolve(strict=True))]
    from analyze_stream_timeline import load_times
    from audit_common_stream_gaps import read_requests, sha256

    receipt = json.loads(args.validated.read_text())
    timing = receipt["timing"]
    start, end = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]
    requests, hashes = read_requests(args.details, load_times, 131072)
    if hashes["details"] != receipt["detail_sha256"]:
        raise ValueError("Expected the accepted request details")
    if abs((max(x[-1] for x in requests) - min(x[0] for x in requests)) - (end - start)) > 0.001:
        raise ValueError("Client window and request timestamps disagree")
    samples = formal_samples(args.server_log, start, end)
    steps = {row["step"] for row in samples}
    if not steps:
        raise ValueError("No complete paired server timer samples in the formal client window")
    step = min(steps)
    first_sample = [row for row in samples if row["step"] == step]
    if {row["rank"] for row in first_sample} != set(RANKS):
        raise ValueError("First server sample is missing a DP leader")
    print(json.dumps({
        "source_sha256": {**hashes, "formal_validation": sha256(args.validated), "engine": sha256(args.server_log)},
        "first_wave_first_token_clusters": initial_first_token_clusters(requests),
        "first_periodic_sample": sorted(first_sample, key=lambda row: row["rank"]),
        "scope": (
            "One same-host cold 128K qualified window. Client arrival timestamps are independent of "
            "the second-resolution server timer logs. Periodic counters describe a preceding batch "
            "of scheduler operations. Model timer names may scale selected representative layers and "
            "overlap; they are not additive device intervals or individual gap attribution."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
