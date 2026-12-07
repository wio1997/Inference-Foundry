"""Identify device work on the later-arriving rank before matched collectives."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_xllm_collective_skew import load


def duration_union(intervals):
    result = 0
    end = 0
    for start, stop in sorted(intervals):
        if stop > end:
            result += stop - max(start, end)
            end = stop
    return result


def compute_intervals(path, device, start, end):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("""
            SELECT task.startNs, task.endNs, names.value
            FROM TASK AS task JOIN COMPUTE_TASK_INFO AS op USING (globalTaskId)
            JOIN STRING_IDS AS names ON names.id=op.name
            LEFT JOIN COMMUNICATION_TASK_INFO AS comm USING (globalTaskId)
            WHERE task.deviceId=? AND task.startNs<? AND task.endNs>? AND comm.globalTaskId IS NULL
            ORDER BY task.startNs
        """, (device, end, start)).fetchall()


def analyze(files, group, operation):
    left, right = [load(file) for file in files]
    boundaries = max(left[1][0], right[1][0]), min(left[1][1], right[1][1])
    windows = defaultdict(list)
    for op in left[2].keys() & right[2].keys():
        if op[1:3] != (group, operation):
            continue
        start0, end0 = left[2][op]
        start1, end1 = right[2][op]
        if min(start0, start1) < boundaries[0] or max(end0, end1) > boundaries[1] or start0 == start1:
            continue
        earlier, ready = ((start0, end0), start1) if start0 < start1 else ((start1, end1), start0)
        windows[int(start0 < start1)].append((earlier[0], min(earlier[1], ready)))

    result = []
    for side, gap_intervals in sorted(windows.items()):
        earliest = min(start for start, _ in gap_intervals)
        latest = max(end for _, end in gap_intervals)
        device = (left, right)[side][0]
        intervals = compute_intervals(files[side], device, earliest, latest)
        starts = [start for start, _, _ in intervals]
        max_duration = max((end - start for start, end, _ in intervals), default=0)
        covered = []
        by_name = defaultdict(list)
        for start, end in gap_intervals:
            begin_index = bisect_left(starts, start - max_duration)
            stop_index = bisect_left(starts, end)
            for op_start, op_end, name in intervals[begin_index:stop_index]:
                clipped = max(start, op_start), min(end, op_end)
                if clipped[0] < clipped[1]:
                    covered.append(clipped)
                    by_name[name].append(clipped)
        window_ns = duration_union(gap_intervals)
        compute_ns = duration_union(covered)
        communications = defaultdict(list)
        for key, (op_start, op_end) in (left, right)[side][2].items():
            for start, end in gap_intervals:
                clipped = max(start, op_start), min(end, op_end)
                if clipped[0] < clipped[1]:
                    communications[key[1:4]].append(clipped)
        communication_intervals = [event for values in communications.values() for event in values]
        communication_ns = duration_union(communication_intervals)
        active_ns = duration_union(covered + communication_intervals)
        result.append({
            "later_device": device, "paired_collectives": len(gap_intervals),
            "earlier_collective_before_later_start_ms": window_ns / 1e6,
            "later_device_compute_inside_window_ms": compute_ns / 1e6,
            "later_device_compute_fraction": compute_ns / window_ns,
            "later_device_communication_inside_window_ms": communication_ns / 1e6,
            "later_device_compute_and_communication_overlap_ms": (compute_ns + communication_ns - active_ns) / 1e6,
            "without_observed_compute_or_collective_ms": (window_ns - active_ns) / 1e6,
            "communication_by_group": [
                {"group": key[0], "operation": key[1], "rank_size": key[2], "active_ms": duration_union(events) / 1e6}
                for key, events in sorted(communications.items())
            ],
            "op_leaders": sorted(({"name": name, "active_ms": duration_union(events) / 1e6}
                                  for name, events in by_name.items()), key=lambda row: -row["active_ms"])[:12],
        })
    return {"group": group, "operation": operation, "observations": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("databases", type=Path, nargs=2)
    parser.add_argument("--group", required=True)
    parser.add_argument("--operation", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.databases, args.group, args.operation), indent=2))
