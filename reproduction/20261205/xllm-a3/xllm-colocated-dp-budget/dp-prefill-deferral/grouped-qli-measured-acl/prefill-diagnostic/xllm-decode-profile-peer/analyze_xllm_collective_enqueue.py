"""Split observed collective start gaps at the linked CANN API return boundary."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from analyze_xllm_collective_skew import load, summarize
from analyze_xllm_precollective_device_work import duration_union


def collect_api_links(path, device):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        links = {}
        for row in db.execute("""
            SELECT name.value, grp.value, typ.value, op.rankSize, op.count,
                   api.startNs, api.endNs, label.value
            FROM COMMUNICATION_OP AS op
            JOIN STRING_IDS AS name ON name.id=op.opName
            JOIN STRING_IDS AS grp ON grp.id=op.groupName
            JOIN STRING_IDS AS typ ON typ.id=op.opType
            JOIN CANN_API AS api ON api.connectionId=op.connectionId
            JOIN STRING_IDS AS label ON label.id=api.name
            WHERE op.deviceId=?
        """, (device,)):
            if row[:5] in links or row[6] < row[5]:
                raise ValueError("Invalid or non-unique CANN API link")
            links[row[:5]] = row[5:]
        return links


def summarize_acl_activity(path, windows):
    if not windows:
        return None
    start = min(a for a, _ in windows)
    end = max(b for _, b in windows)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        calls = db.execute("""
            SELECT api.startNs, api.endNs, label.value
            FROM CANN_API AS api JOIN STRING_IDS AS label ON label.id=api.name
            JOIN ENUM_API_TYPE AS category ON category.id=api.type
            WHERE category.name='acl' AND api.startNs<? AND api.endNs>?
            ORDER BY api.startNs
        """, (end, start)).fetchall()

    by_name = defaultdict(list)
    cursor = 0
    active = []
    for start, end in sorted(windows):
        active = [call for call in active if call[1] > start]
        while cursor < len(calls) and calls[cursor][0] < end:
            call = calls[cursor]
            if call[1] > start:
                active.append(call)
            cursor += 1
        for entry, returned, name in active:
            clipped = max(start, entry), min(end, returned)
            if clipped[0] < clipped[1]:
                by_name[name].append(clipped)

    seen = duration_union(event for intervals in by_name.values() for event in intervals)
    return {
        "any_acl_api_ms": seen / 1e6,
        "uncovered_by_acl_api_ms": (duration_union(windows) - seen) / 1e6,
        "acl_api_leaders": sorted(
            ({"name": name, "active_ms": duration_union(intervals) / 1e6} for name, intervals in by_name.items()),
            key=lambda row: -row["active_ms"],
        )[:10],
    }


def analyze(files, group, operation):
    left, right = [load(file) for file in files]
    limits = max(left[1][0], right[1][0]), min(left[1][1], right[1][1])
    api = [collect_api_links(file, item[0]) for file, item in zip(files, (left, right))]
    labels = Counter()
    before_return = []
    before_entry = []
    after_return = []
    start_after_api_return = []
    already_returned = 0
    late_devices = Counter()
    pre_entry_windows = defaultdict(list)
    for key in left[2].keys() & right[2].keys():
        if key[1:3] != (group, operation):
            continue
        a, b = left[2][key], right[2][key]
        if min(a[0], b[0]) < limits[0] or max(a[1], b[1]) > limits[1] or a[0] == b[0]:
            continue
        side = int(a[0] < b[0])
        early, late = (a, b) if side else (b, a)
        gap_start, gap_end = early[0], min(early[1], late[0])
        api_start, api_end, label = api[side][key]
        entry = min(gap_end, max(gap_start, api_start))
        split = min(gap_end, max(gap_start, api_end))
        before_entry.append(entry - gap_start)
        if entry > gap_start:
            pre_entry_windows[side].append((gap_start, entry))
        before_return.append(split - gap_start)
        after_return.append(gap_end - split)
        start_after_api_return.append(late[0] - api_end)
        already_returned += int(api_end <= gap_start)
        late_devices[(left, right)[side][0]] += 1
        labels[label] += 1
    return {
        "group": group, "operation": operation, "paired_collectives": len(after_return),
        "linked_api_names": dict(labels), "later_devices": dict(late_devices),
        "api_returned_before_peer_device_started": already_returned,
        "earlier_windows_before_later_api_return_ms": sum(before_return) / 1e6,
        "earlier_windows_before_later_api_entry_ms": sum(before_entry) / 1e6,
        "earlier_windows_inside_later_api_call_ms": (sum(before_return) - sum(before_entry)) / 1e6,
        "earlier_windows_after_later_api_return_ms": sum(after_return) / 1e6,
        "later_device_start_minus_linked_api_return": summarize(start_after_api_return),
        "acl_activity_before_linked_api_entry": {
            str((left, right)[side][0]): summarize_acl_activity(files[side], windows)
            for side, windows in sorted(pre_entry_windows.items())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("databases", type=Path, nargs=2)
    parser.add_argument("--group", required=True)
    parser.add_argument("--operation", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.databases, args.group, args.operation), indent=2))
