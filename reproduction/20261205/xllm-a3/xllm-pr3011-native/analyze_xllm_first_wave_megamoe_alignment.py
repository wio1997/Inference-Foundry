"""Compare start and finish dispersion of long MegaMoE calls across retained devices."""

import argparse
from collections import namedtuple
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from summarize_xllm_first_wave_device_profile import NS_PER_SECOND, clipped, leaders, milliseconds


Call = namedtuple("Call", "start end rows stream task")
END_TOLERANCE_NS = 250_000
LONG_CALL_NS = 500_000_000
WINDOW_SECONDS = (4, 12)


def read_device(path, left, right):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ((device,),) = db.execute("SELECT DISTINCT deviceId FROM TASK").fetchall()
        begin, end = db.execute("SELECT startTimeNs, endTimeNs FROM SESSION_TIME_INFO").fetchone()
        if not begin <= left < right <= end:
            raise ValueError(f"Device {device} does not cover the comparison window")
        params = (device, right + END_TOLERANCE_NS, left)
        raw_calls = db.execute("""
            SELECT DISTINCT t.startNs, t.endNs, shapes.value, t.streamId, t.globalTaskId
            FROM TASK AS t JOIN COMPUTE_TASK_INFO AS c USING(globalTaskId)
            JOIN STRING_IDS AS names ON names.id=c.name
            JOIN STRING_IDS AS shapes ON shapes.id=c.outputShapes
            WHERE t.deviceId=? AND t.startNs<? AND t.endNs>? AND names.value='MegaMoe'
            ORDER BY t.startNs
        """, params).fetchall()
        activity = db.execute("""
            SELECT DISTINCT t.startNs, t.endNs, COALESCE(hname.value, cname.value, 'unlabeled'),
                   h.globalTaskId IS NOT NULL
            FROM TASK AS t LEFT JOIN COMPUTE_TASK_INFO AS c USING(globalTaskId)
            LEFT JOIN COMMUNICATION_TASK_INFO AS h USING(globalTaskId)
            LEFT JOIN STRING_IDS AS cname ON cname.id=c.name
            LEFT JOIN STRING_IDS AS hname ON hname.id=h.name
            WHERE t.deviceId=? AND t.startNs<? AND t.endNs>?
        """, params).fetchall()
    calls = []
    for start, end, shape, stream, task in raw_calls:
        match = re.match(r'^"?(\d+),5120;', shape)
        if match:
            calls.append(Call(start, end, int(match[1]), stream, task))
    return device, calls, activity


def ms(ns):
    return ns / 1_000_000


def summarize_group(matches, activity, origin):
    latest_device = max(matches, key=lambda device: matches[device].start)
    first_start = min(call.start for call in matches.values())
    last_start = matches[latest_device].start
    first_end = min(call.end for call in matches.values())
    last_end = max(call.end for call in matches.values())
    late_activity = activity[latest_device]
    all_tasks = clipped([row[:3] for row in late_activity], first_start, last_start)
    communication = clipped([row[:3] for row in late_activity if row[3]], first_start, last_start)
    return {
        "output_rows": matches[latest_device].rows,
        "start_span_ms": ms(last_start - first_start),
        "finish_span_ms": ms(last_end - first_end),
        "common_overlap_ms": ms(max(0, first_end - last_start)),
        "latest_device": latest_device,
        "latest_device_preentry_task_union_ms": milliseconds(all_tasks),
        "latest_device_preentry_explicit_communication_union_ms": milliseconds(communication),
        "latest_device_preentry_leaders": leaders(all_tasks),
        "calls": [{
            "device": device,
            "start_from_release_ms": ms(call.start - origin),
            "end_from_release_ms": ms(call.end - origin),
            "duration_ms": ms(call.end - call.start),
            "stream_id": call.stream,
            "global_task_id": call.task,
        } for device, call in sorted(matches.items())],
    }


def analyze(capture, paths, reference):
    raw = capture.read_bytes()
    metadata = json.loads(raw, parse_float=Decimal)
    if metadata["start_http_status"] != 200 or metadata["capture_seconds_requested"] < WINDOW_SECONDS[1]:
        raise ValueError("Expected the first-wave device capture")
    origin = int(metadata["release_wall_epoch_seconds"] * NS_PER_SECOND)
    left, right = (origin + second * NS_PER_SECOND for second in WINDOW_SECONDS)
    devices = [read_device(path, left, right) for path in paths]
    calls = {device: rows for device, rows, _ in devices}
    activity = {device: rows for device, _, rows in devices}
    if len(calls) != len(paths) or len(calls) < 2 or reference not in calls:
        raise ValueError("Expected distinct devices including the reference")

    groups = []
    rejected = []
    for anchor in calls[reference]:
        if not (left <= anchor.start and anchor.end <= right and anchor.end - anchor.start >= LONG_CALL_NS):
            continue
        matches = {
            device: [call for call in rows
                     if call.rows == anchor.rows and abs(call.end - anchor.end) <= END_TOLERANCE_NS]
            for device, rows in calls.items()
        }
        counts = {device: len(rows) for device, rows in matches.items()}
        if any(count != 1 for count in counts.values()):
            rejected.append({"reference_task": anchor.task, "matches_per_device": counts})
            continue
        groups.append(summarize_group({device: rows[0] for device, rows in matches.items()}, activity, origin))
    return {
        "scope": (
            "Partial diagnostic from exported device databases on the source host epoch. "
            "A same-shape finish match suggests association. It has no shared collective ID. "
            "Start dispersion and common overlap can include work or waits inside the fused call. "
            "Explicit communication is part of task coverage. Device unions can overlap."
        ),
        "capture_sha256": sha256(raw).hexdigest(),
        "release_wall_epoch_ns": origin,
        "window_seconds_from_release": WINDOW_SECONDS,
        "reference_device": reference,
        "covered_devices": sorted(calls),
        "minimum_reference_duration_ms": ms(LONG_CALL_NS),
        "maximum_finish_distance_from_reference_ms": ms(END_TOLERANCE_NS),
        "matches": groups,
        "ambiguous_or_incomplete_matches": rejected,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    parser.add_argument("--reference-device", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture, args.databases, args.reference_device), indent=2))
