"""Measure activity in the retained first-wave capture on each device clock."""

import argparse
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from statistics import median


NS_PER_SECOND = 1_000_000_000
WINDOWS = ((0, 4), (4, 12), (12, 16))


def union(intervals):
    total = 0
    tail = None
    for start, end in sorted(intervals):
        if tail is None or start >= tail:
            total += end - start
        elif end > tail:
            total += end - tail
        tail = end if tail is None else max(tail, end)
    return total


def clipped(records, left, right):
    return [(max(a, left), min(b, right), name) for a, b, name in records if a < right and b > left]


def milliseconds(records):
    return union((a, b) for a, b, _ in records) / 1_000_000


def leaders(records):
    groups = defaultdict(list)
    for start, end, name in records:
        groups[name].append((start, end))
    stats = ({"name": name, "count": len(rows), "union_ms": union(rows) / 1_000_000}
             for name, rows in groups.items())
    return sorted(stats, key=lambda row: (-row["union_ms"], row["name"]))[:10]


def mega_moe_shapes(records, left, right):
    groups = defaultdict(list)
    for start, end, shape in records:
        if start >= right or end <= left:
            continue
        match = re.match(r'^"?(\d+),5120;', shape or "")
        rows = int(match[1]) if match else None
        groups[rows].append((start, end))
    return sorted(({
        "output_rows": rows,
        "calls_intersecting_window": len(events),
        "full_call_median_ms": median(b-a for a, b in events) / 1_000_000,
        "full_call_max_ms": max(b-a for a, b in events) / 1_000_000,
        "clipped_union_ms": union((max(a, left), min(b, right)) for a, b in events) / 1_000_000,
    } for rows, events in groups.items()), key=lambda row: -row["clipped_union_ms"])


def read_device(path, origin, duration):
    limit = origin + duration * NS_PER_SECOND
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        devices = db.execute("SELECT DISTINCT deviceId FROM TASK").fetchall()
        (device,), = devices
        begin, end = db.execute("SELECT startTimeNs, endTimeNs FROM SESSION_TIME_INFO").fetchone()
        if not begin <= origin < limit <= end:
            raise ValueError(f"Device {device} does not cover the requested wall-clock interval")
        params = (device, limit, origin)
        compute = db.execute("""
            SELECT t.startNs, t.endNs, s.value
            FROM TASK AS t JOIN COMPUTE_TASK_INFO AS c USING(globalTaskId)
            JOIN STRING_IDS AS s ON s.id=c.name
            LEFT JOIN COMMUNICATION_TASK_INFO AS h USING(globalTaskId)
            WHERE t.deviceId=? AND t.startNs<? AND t.endNs>? AND h.globalTaskId IS NULL
        """, params).fetchall()
        communication = db.execute("""
            SELECT t.startNs, t.endNs, COALESCE(s.value, 'communication')
            FROM TASK AS t JOIN COMMUNICATION_TASK_INFO AS c USING(globalTaskId)
            LEFT JOIN STRING_IDS AS s ON s.id=c.name
            WHERE t.deviceId=? AND t.startNs<? AND t.endNs>?
        """, params).fetchall()
        mega_moe = db.execute("""
            SELECT t.startNs, t.endNs, shapes.value
            FROM TASK AS t JOIN COMPUTE_TASK_INFO AS c USING(globalTaskId)
            JOIN STRING_IDS AS names ON names.id=c.name
            LEFT JOIN STRING_IDS AS shapes ON shapes.id=c.outputShapes
            WHERE t.deviceId=? AND t.startNs<? AND t.endNs>? AND names.value='MegaMoe'
        """, params).fetchall()
        tasks = db.execute("""
            SELECT startNs, endNs, 'activity' FROM TASK
            WHERE deviceId=? AND startNs<? AND endNs>?
        """, params).fetchall()
        api = db.execute("""
            SELECT a.startNs, a.endNs, s.value FROM CANN_API AS a
            JOIN STRING_IDS AS s ON s.id=a.name
            WHERE a.startNs<? AND a.endNs>? AND (
                lower(s.value) LIKE '%synchronize%' OR lower(s.value) LIKE '%memcpy%')
        """, (limit, origin)).fetchall()
    if not compute or not tasks:
        raise ValueError(f"Device {device} has no retained compute activity")

    windows = []
    for start, stop in ((0, duration), *WINDOWS):
        if stop > duration:
            continue
        left, right = origin + NS_PER_SECOND * start, origin + NS_PER_SECOND * stop
        c, h, a, calls = [clipped(rows, left, right) for rows in (compute, communication, tasks, api)]
        windows.append({"relative_seconds": [start, stop],
                        "all_task_union_ms": milliseconds(a),
                        "compute_union_ms": milliseconds(c),
                        "communication_union_ms": milliseconds(h),
                        "compute_communication_joint_union_ms": milliseconds(c + h),
                        "host_sync_copy_api_union_ms": milliseconds(calls),
                        "compute_leaders": leaders(c), "communication_leaders": leaders(h),
                        "host_sync_copy_api_leaders": leaders(calls),
                        "mega_moe_by_output_rows": mega_moe_shapes(mega_moe, left, right)})
    return {"device": device, "sqlite_sha256": sha256(path.read_bytes()).hexdigest(),
            "session_from_release_seconds": [(begin-origin)/NS_PER_SECOND, (end-origin)/NS_PER_SECOND],
            "windows": windows}


def analyze(capture, paths):
    raw = capture.read_bytes()
    c = json.loads(raw, parse_float=Decimal)
    origin = int(c["release_wall_epoch_seconds"] * NS_PER_SECOND)
    duration = c["capture_seconds_requested"]
    if c["start_http_status"] != 200 or len(c["samples"]) != duration:
        raise ValueError("The capture does not have complete workload samples")
    devices = [read_device(path, origin, duration) for path in paths]
    ids = sorted(row["device"] for row in devices)
    if len(set(ids)) != len(ids):
        raise ValueError("Expected distinct device databases")
    return {
        "scope": "Partial diagnostic from exported device databases. Device and API times use the source host epoch. Unions are per device and cannot be added as consecutive time.",
        "capture_sha256": sha256(raw).hexdigest(), "capture_start_http_status": c["start_http_status"],
        "capture_stop_http_status": c.get("stop_http_status"), "release_wall_epoch_ns": origin,
        "covered_devices": ids,
        "first_text_by_sample": [row["streams_with_first_text"] for row in c["samples"]],
        "devices": devices,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture, args.databases), indent=2))
