"""Separate host time before, inside and after the observed Decode worker."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def audit(trace):
    raw = trace.read_bytes()
    data = json.loads(raw)
    assert data["reason"] == "second_prefill" and not data["truncated"]
    begin, end = data["begin_ns"], data["end_ns"]
    workers = {row["step"]: row for row in data["events"]
               if row["stage"] == "worker" and begin <= row["start_ns"] < end}
    rows = []
    for row in data["events"]:
        if (row["stage"] != "dispatch" or row.get("mode") != "DECODE"
                or not begin <= row["start_ns"] < row["end_ns"] <= end):
            continue
        inner = workers[row["step"]]
        assert inner["mode"] == "TARGET_VERIFY"
        assert row["start_ns"] <= inner["start_ns"] <= inner["end_ns"] <= row["end_ns"]
        rows.append({"step": row["step"], "pre_worker_ms": (inner["start_ns"] - row["start_ns"]) / 1e6,
                     "worker_ms": (inner["end_ns"] - inner["start_ns"]) / 1e6,
                     "post_worker_ms": (row["end_ns"] - inner["end_ns"]) / 1e6})
    assert rows
    labels = ("pre_worker_ms", "worker_ms", "post_worker_ms")
    return {"scope": "Nested host timestamps of complete local Decode dispatch calls. Includes any waits in these calls; does not assign device-execution time.",
            "trace_sha256": sha256(raw).hexdigest(), "decode_dispatches": len(rows),
            "total_ms": {label: sum(row[label] for row in rows) for label in labels},
            "median_ms": {label: median(row[label] for row in rows) for label in labels}, "entries": rows}


def audit_subcalls(trace):
    raw = trace.read_bytes()
    state = json.loads(raw)
    assert state["reason"] == "second_prefill" and not state["truncated"]
    begin, end = state["begin_ns"], state["end_ns"]
    events = state["events"]
    workers = {row["step"]: row for row in events
               if row["stage"] == "worker" and begin <= row["start_ns"] < end}
    records = []
    labels = ("prepare_launch", "cpu_sequence_lengths", "forward_stream_wait", "resolve_forward_inputs")
    for dispatch in events:
        if (dispatch["stage"] != "dispatch" or dispatch.get("mode") != "DECODE"
                or not begin <= dispatch["start_ns"] < dispatch["end_ns"] <= end):
            continue
        step = dispatch["step"]
        worker = workers[step]
        assert worker["mode"] == "TARGET_VERIFY"
        start, finish = dispatch["start_ns"], worker["start_ns"]
        children = [r for r in events if r["stage"] in labels and r.get("step") == step
                    and start <= r["start_ns"] < r["end_ns"] <= finish]
        assert len(children) == len(labels)
        times = {r["stage"]: (r["end_ns"] - r["start_ns"]) / 1e6 for r in children}
        assert set(times) == set(labels)
        times["unassigned_pre_worker_ms"] = (finish - start) / 1e6 - sum(times.values())
        times["step"] = step
        records.append(times)
    assert records
    fields = (*labels, "unassigned_pre_worker_ms")
    return {"scope": f"Closed host intervals before {len(records)} local Decode workers; excludes device time attribution.",
            "trace_sha256": sha256(raw).hexdigest(), "records": records,
            "total_ms": {name: sum(r[name] for r in records) for name in fields},
            "median_ms": {name: median(r[name] for r in records) for name in fields}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--subcalls", action="store_true")
    args = parser.parse_args()
    print(json.dumps((audit_subcalls if args.subcalls else audit)(args.trace), indent=2, allow_nan=False))
