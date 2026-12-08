"""Bind unnamed CANN tasks to raw kernel names and submitted host operators."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from summarize_phase_windows import coverage


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def native_tasks(profile, kind):
    db, = profile.glob("ascend_pytorch_profiler_*.db")
    with sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True) as conn:
        tasks = conn.execute("""
            SELECT t.startNs, t.endNs, t.globalTaskId, t.deviceId, t.streamId, t.taskId, t.connectionId
            FROM TASK t JOIN STRING_IDS ty ON t.taskType = ty.id
            LEFT JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
            LEFT JOIN STRING_IDS name ON c.name = name.id
            WHERE ty.value = ? AND name.value IS NULL
        """, (kind,)).fetchall()
        if not tasks or len({row[2] for row in tasks}) != len(tasks):
            raise ValueError(f"Empty or duplicate task IDs for {kind}")
        submit_apis = defaultdict(set)
        wanted = {task[-1] for task in tasks}
        for connection_id, name in conn.execute("""
            SELECT map.connectionId, name.value
            FROM CONNECTION_IDS map JOIN PYTORCH_API p ON map.id = p.connectionId
            JOIN STRING_IDS name ON p.name = name.id
            WHERE p.type = 50001
        """):
            if connection_id in wanted:
                submit_apis[connection_id].add(name)
    return db, tasks, submit_apis


def exported_names(task_csv, kind, tasks):
    wanted = {task[3:6] for task in tasks}
    result = defaultdict(list)
    with task_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["kernel_type"] != kind:
                continue
            identity = (int(row["Device_id"]), int(row["stream_id"]), int(row["task_id"]))
            if identity in wanted:
                start, end = (int(Decimal(row[key].strip()) * 1000) for key in ("task_start(us)", "task_stop(us)"))
                result[identity].append((start, end, row["kernel_name"]))
    return result


def recover(profile, kind, max_clock_offset_ns):
    db, tasks, submit_apis = native_tasks(profile, kind)
    task_csv = profile / "task_time.csv"
    exported = exported_names(task_csv, kind, tasks)
    claimed = set()
    buckets = defaultdict(list)
    missing = defaultdict(list)
    clock_offsets = []
    for start, end, _, device, stream, task, connection in tasks:
        identity = (device, stream, task)
        interval = (start, end)
        entries = [(csv_start, csv_end, name) for csv_start, csv_end, name in exported[identity]
                   if abs(start - csv_start) <= max_clock_offset_ns and abs(end - csv_end) <= max_clock_offset_ns]
        if len(entries) != 1 or (*identity, *entries[0]) in claimed:
            missing["ambiguous_or_missing_csv_interval"].append(interval)
            continue
        csv_start, csv_end, name = entries[0]
        claimed.add((*identity, csv_start, csv_end, name))
        clock_offsets.append(max(abs(start - csv_start), abs(end - csv_end)))
        if not name or name == "N/A":
            missing["missing_exported_kernel_name"].append(interval)
            continue
        family = re.sub(r"_[a-f\d]{24,}_[\d]+$", "", name)
        apis = tuple(sorted(submit_apis[connection]))
        buckets[(family, apis)].append(interval)
    groups = [{"kernel_family": name, "bound_host_operators": apis, **coverage(intervals)}
              for (name, apis), intervals in buckets.items()]
    groups.sort(key=lambda group: (-group["union_ms"], group["kernel_family"], group["bound_host_operators"]))
    return {"kind": kind, "device_db_sha256": file_sha256(db), "task_csv_sha256": file_sha256(task_csv),
            "all_unnamed_tasks": coverage([(row[0], row[1]) for row in tasks]),
            "uniquely_bound_tasks": len(claimed), "max_matched_timestamp_offset_ns": max(clock_offsets, default=None),
            "unresolved": {name: coverage(intervals) for name, intervals in sorted(missing.items())},
            "groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    args = parser.parse_args()
    results = {}
    for phase, kind in (("prefill", "KERNEL_MIX_AIC"), ("decode", "AI_CORE")):
        directory, = (args.windows / f"rank0-{phase}").glob("*/ASCEND_PROFILER_OUTPUT")
        results[phase] = recover(directory, kind, 2000)
    print(json.dumps({"scope": "Recover unnamed rank-0 tasks in the diagnostic cold 128K capture. CSV binding "
                       "requires the same device, stream and task ID, with both timestamps within 2 microseconds. "
                       "Host operators use the profiler connection IDs. Counts and device coverage are rank-local.",
                      "windows": results}, indent=2))
