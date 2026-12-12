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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(audit(parser.parse_args().trace), indent=2, allow_nan=False))
