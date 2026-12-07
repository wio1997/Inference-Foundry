"""Pair identical collective operations in independent CANN device databases."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median, quantiles


def load(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        device, = db.execute("SELECT deviceId FROM RANK_DEVICE_MAP").fetchone()
        session, = db.execute("SELECT startTimeNs,endTimeNs FROM SESSION_TIME_INFO").fetchall()
        operations = {}
        for row in db.execute("""
            SELECT name.value, grp.value, typ.value, op.rankSize, op.count, op.startNs, op.endNs
            FROM COMMUNICATION_OP AS op
            JOIN STRING_IDS AS name ON name.id=op.opName
            JOIN STRING_IDS AS grp ON grp.id=op.groupName
            JOIN STRING_IDS AS typ ON typ.id=op.opType
            WHERE op.deviceId=?
        """, (device,)):
            key, start, end = row[:5], row[5], row[6]
            if key in operations or end < start:
                raise ValueError("Duplicate collective identity or invalid device timestamps")
            operations[key] = (start, end)
    return device, session, operations


def summarize(values):
    return {"median_ms": median(values) / 1e6,
            "p95_ms": quantiles(values, n=100, method="inclusive")[94] / 1e6 if len(values) > 1 else values[0] / 1e6}


def compare(reference, other):
    device0, session0, ops0 = reference
    device1, session1, ops1 = other
    start_limit = max(session0[0], session1[0])
    end_limit = min(session0[1], session1[1])
    if start_limit >= end_limit:
        raise ValueError("The capture windows do not overlap")
    matched = defaultdict(list)
    for key in sorted(ops0.keys() & ops1.keys()):
        start0, end0 = ops0[key]
        start1, end1 = ops1[key]
        if min(start0, start1) < start_limit or max(end0, end1) > end_limit:
            continue
        matched[key[1:4]].append((start0, end0, start1, end1))
    groups = []
    for (group, kind, rank_size), intervals in matched.items():
        a = [abs(a0 - a1) for a0, _, a1, _ in intervals]
        b = [abs(b0 - b1) for _, b0, _, b1 in intervals]
        same_window = [max(0, min(b0, b1) - max(a0, a1)) for a0, b0, a1, b1 in intervals]
        first_start = [min(abs(a0 - a1), b0 - a0 if a0 <= a1 else b1 - a1) for a0, b0, a1, b1 in intervals]
        groups.append({
            "group": group, "operation": kind, "rank_size": rank_size, "paired_operations": len(intervals),
            "start_gap": summarize(a), "finish_gap": summarize(b),
            "observed_overlap": summarize(same_window),
            "sum_earlier_device_before_peer_start_ms": sum(first_start) / 1e6,
            "earlier_start_by_device": {str(device0): sum(a0 < a1 for a0, _, a1, _ in intervals),
                                        str(device1): sum(a1 < a0 for a0, _, a1, _ in intervals)},
        })
    return {"devices": [device0, device1], "events_per_device": [len(ops0), len(ops1)], "shared_groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("peer", type=Path, nargs="+")
    args = parser.parse_args()
    baseline = load(args.reference)
    print(json.dumps([compare(baseline, load(peer)) for peer in args.peer], indent=2))
