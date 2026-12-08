"""Summarize rank-local DeepInfer phase traces without adding overlapping intervals."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def milliseconds(ns):
    return round(ns / 1_000_000, 6)


def coverage(intervals):
    union = 0
    last_end = 0
    for start, end in sorted(intervals):
        union += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    return {"count": len(intervals), "union_ms": milliseconds(union),
            "sum_ms": milliseconds(sum(end - start for start, end in intervals))}


def phase_summary(root, phase, rank):
    directory = root / f"rank{rank}-{phase}"
    metadata = json.loads((directory / "window.json").read_text())
    if (metadata["rank"], metadata["phase"], metadata["explicit_device_sync"]) != (rank, phase, True):
        raise ValueError(f"Unexpected marker scope for {phase}")
    db, = directory.glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")
    marker = f"TASK18_DEEPINFER_{phase}_RANK{rank}"
    with sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True) as conn:
        (host_start, host_end), = conn.execute("""
            SELECT CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER)
            FROM PYTORCH_API p JOIN STRING_IDS s ON p.name = s.id WHERE s.value = ?
        """, (marker,))
        tasks = conn.execute("""
            SELECT t.startNs, t.endNs, t.deviceId, t.globalTaskId, tn.value, cn.value
            FROM TASK t LEFT JOIN STRING_IDS tn ON t.taskType = tn.id
            LEFT JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
            LEFT JOIN STRING_IDS cn ON c.name = cn.id
        """).fetchall()
        collectives = conn.execute("""
            SELECT startNs, endNs FROM COMMUNICATION_OP
        """).fetchall()

    if (not tasks or host_end <= host_start or len({task[2] for task in tasks}) != 1
            or len({task[3] for task in tasks}) != len(tasks)
            or any(end < start or not kind for start, end, _, _, kind, _ in tasks)
            or any(end < start for start, end in collectives)):
        raise ValueError(f"Ambiguous or incomplete task intervals for {phase}")
    categories = defaultdict(list)
    names = defaultdict(list)
    for start, end, _, _, kind, name in tasks:
        if kind.startswith("KERNEL_") or kind in {"AI_CPU", "AI_CORE", "AI_VECTOR_CORE"}:
            category = "kernel"
            names[(name or "unnamed", kind)].append((start, end))
        elif "WAIT" in kind:
            category = "wait"
        elif "SDMA" in kind or "MEMCPY" in kind:
            category = "data_movement"
        else:
            category = "other"
        categories[category].append((start, end))
    device_start = min(task[0] for task in tasks)
    device_end = max(task[1] for task in tasks)
    top_kernels = [{"name": name, "kind": kind, **coverage(intervals)}
                   for (name, kind), intervals in names.items()]
    top_kernels.sort(key=lambda op: (-op["union_ms"], op["name"], op["kind"]))
    digest = sha256()
    with db.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return {"marker": marker, "scope": metadata, "device_trace_sqlite_sha256": digest.hexdigest(),
            "host_marker_ms": milliseconds(host_end - host_start),
            "device_task_span_ms": milliseconds(device_end - device_start),
            "device_tasks": coverage([(start, end) for start, end, *_ in tasks]),
            "device_task_categories": {name: coverage(intervals) for name, intervals in sorted(categories.items())},
            "communication_op_intervals": coverage(collectives), "top_kernels": top_kernels[:24]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    results = {phase: phase_summary(args.windows, phase, args.rank) for phase in ("prefill", "decode")}
    print(json.dumps({"scope": "Isolated 910C DeepInfer C16 cold 128K diagnostic, 128 output tokens. "
                      "CPU marker and device task windows have their own boundaries. Device interval unions "
                      "are rank-local, can overlap across categories, and do not establish the critical path.",
                      "windows": results}, indent=2))
