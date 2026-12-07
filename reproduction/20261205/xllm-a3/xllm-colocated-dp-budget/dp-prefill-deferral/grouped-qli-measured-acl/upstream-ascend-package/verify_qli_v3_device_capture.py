"""Check for the packaged QLI V3 operator in a CANN device capture."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median


OPERATOR = "xllmkernelquantlightningindexerv3va"


def inspect(path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        rank, device = db.execute("SELECT rankId, deviceId FROM RANK_DEVICE_MAP").fetchone()
        window_start, window_end = db.execute(
            "SELECT startTimeNs, endTimeNs FROM SESSION_TIME_INFO"
        ).fetchone()
        tasks = db.execute("""
            SELECT task.startNs, task.endNs, name.value, kind.value
            FROM TASK AS task JOIN COMPUTE_TASK_INFO AS info USING (globalTaskId)
            JOIN STRING_IDS AS name ON name.id=info.name
            JOIN STRING_IDS AS kind ON kind.id=info.opType
            WHERE task.deviceId=? AND task.startNs>=? AND task.endNs<=?
              AND task.endNs>task.startNs
              AND (instr(lower(replace(name.value, '_', '')), ?)>0
                   OR instr(lower(replace(kind.value, '_', '')), ?)>0)
            ORDER BY task.startNs
        """, (device, window_start, window_end, OPERATOR, OPERATOR)).fetchall()
        api_calls = dict(db.execute("""
            SELECT names.value, count(*)
            FROM CANN_API AS api JOIN STRING_IDS AS names ON names.id=api.name
            WHERE api.startNs>=? AND api.endNs<=?
              AND instr(lower(replace(names.value, '_', '')), ?)>0
            GROUP BY names.value
        """, (window_start, window_end, OPERATOR)))

    duration_ns = [end - start for start, end, _, _ in tasks]
    covered_ns = 0
    end_ns = window_start
    for start, end, _, _ in tasks:
        covered_ns += max(0, end - max(start, end_ns))
        end_ns = max(end_ns, end)
    return {
        "db_rank_id": rank,
        "device": device,
        "capture_ms": (window_end - window_start) / 1e6,
        "device_tasks": len(tasks),
        "device_task_names": Counter(name for _, _, name, _ in tasks),
        "device_op_types": Counter(kind for _, _, _, kind in tasks),
        "device_task_median_us": median(duration_ns) / 1e3 if duration_ns else None,
        "device_busy_union_ms": covered_ns / 1e6,
        "host_api_records": api_calls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("databases", type=Path, nargs="+")
    parser.add_argument("--expect-device", action=argparse.BooleanOptionalAction, required=True)
    args = parser.parse_args()
    result = [inspect(path) for path in args.databases]
    if len({row["device"] for row in result}) != len(result):
        raise SystemExit("Expected distinct captured devices")
    print(json.dumps(result, indent=2))
    if any(bool(row["device_tasks"]) != args.expect_device for row in result):
        raise SystemExit("Device operator coverage did not match the selected arm")
