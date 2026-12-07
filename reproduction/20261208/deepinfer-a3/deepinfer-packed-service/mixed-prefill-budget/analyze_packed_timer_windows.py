"""Summarize the driver-rank timer windows wholly inside a packed AISBench phase."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import median


LINE = re.compile(
    r"\[(?:INFO|DEBUG) (\d\d-\d\d \d\d:\d\d:\d\d) stats_logger\.py:\d+\] "
    r"RANK (\d+), GPU \d+, step (\d+), \[(cpu|cuda|stats)\] \((.*)\)"
)
TIMER = re.compile(r"([^ ]+) cur[\d.]+ms/mean([\d.]+)ms/max([\d.]+)ms/(\d+)calls/")
RANKS = (0, 4, 8, 12)
FIELDS = ("launch_forward", "engine_step:decode", "engine_step:prefill", "device_forward", "device_sample")


def parse_windows(text, reference):
    records = defaultdict(dict)
    for line in text.splitlines():
        if (match := LINE.search(line)) is None:
            continue
        stamp, rank, step, group, payload = match.groups()
        if int(rank) not in RANKS:
            continue
        timestamp = datetime.strptime(stamp, "%m-%d %H:%M:%S").replace(year=reference.year, tzinfo=timezone.utc)
        if timestamp - reference > timedelta(days=180):
            timestamp = timestamp.replace(year=timestamp.year - 1)
        if reference - timestamp > timedelta(days=180):
            timestamp = timestamp.replace(year=timestamp.year + 1)
        record = records[int(rank), int(step)]
        record.setdefault("timestamps", []).append(timestamp.timestamp())
        if group != "stats":
            for name, mean, maximum, count in TIMER.findall(payload):
                if name in FIELDS:
                    record[name] = {"mean_ms": float(mean), "max_ms": float(maximum), "calls": int(count)}
        elif (count := re.search(r"\brunning (\d+)", payload)) is not None:
            record["running"] = int(count.group(1))
    return records


def classify(row):
    prefill = row.get("engine_step:prefill", {}).get("calls", 0)
    decode = row.get("engine_step:decode", {}).get("calls", 0)
    forward = row.get("device_forward", {}).get("calls", 0)
    if forward == 0 or "running" not in row:
        return "unclassified"
    if decode and prefill:
        return "mixed"
    if prefill and not decode:
        return "prefill_without_local_decode"
    if row["running"] > 0 and decode == forward:
        return "all_calls_active_decode"
    return "placeholder_or_partial_decode"


def summarize(rows):
    averages = {}
    for name in FIELDS:
        present = [row[name] for row in rows if name in row]
        if present:
            count = sum(r["calls"] for r in present)
            averages[name] = {
                "rank_calls": count, "rank_windows": len(present),
                "weighted_mean_ms": round(sum(r["mean_ms"] * r["calls"] for r in present) / count, 4),
                "median_window_mean_ms": median(r["mean_ms"] for r in present),
                "max_ms": max(r["max_ms"] for r in present),
            }
    return {"rank_windows": len(rows), "metrics": averages}


def analyze(engine, receipt):
    raw = engine.read_bytes()
    measured = receipt.read_bytes()
    timing = json.loads(measured)["timing"]
    start, end = (timing[f"SQLite_{side}_request_wall"] for side in ("first", "last"))
    reference = datetime.fromtimestamp(start, timezone.utc)
    rows = parse_windows(raw.decode(errors="replace"), reference)
    retained = defaultdict(list)
    previous = {}
    for (rank, step), row in sorted(rows.items()):
        lower = previous.get(rank)
        upper = max(row["timestamps"])
        previous[rank] = min(row["timestamps"])
        # Log emission is asynchronous. Keep a margin for its second-level timestamps.
        if lower is not None and start + 1 <= lower <= upper <= end - 1:
            retained[classify(row)].append(row)
    return {
        "input_tokens": json.loads(measured)["request"]["input_tokens"],
        "engine_log_sha256": hashlib.sha256(raw).hexdigest(),
        "formal_receipt_sha256": hashlib.sha256(measured).hexdigest(),
        "formal_client_wall_s": end - start,
        "ranks": list(RANKS),
        "classification": "per driver rank; active decode requires no logged prefill, one local decode per device forward and active sequences on the reporting step; mixed means both logged; timers use separate CPU and NPU boundaries",
        "windows": {name: summarize(groups) for name, groups in sorted(retained.items())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_log", type=Path)
    parser.add_argument("formal_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.engine_log, args.formal_receipt), ensure_ascii=False))
