"""Tie the captured target replay to Ascend connection IDs and a unique model ID."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


def micros(event, field):
    return Decimal(str(event[field]).strip())


def union(intervals):
    total = Decimal(0)
    right = None
    for start, end in sorted(intervals):
        total += end - (start if right is None else max(start, min(end, right)))
        right = end if right is None else max(right, end)
    return total


def audit(run, export, sqlite):
    cap_path = run / "target-profile/capture.json"
    cap = json.loads(cap_path.read_bytes())
    if (cap["rank"], cap["graph_rows"], cap["requests"], cap["stopped"]) != (0, 10, 2, True):
        raise ValueError("Unexpected target domain or incomplete profile")
    validated, independent = (json.loads(p.read_bytes()) for p in (run / "aisbench/formal_65536_validated.json", sqlite))
    phase, = (x for x in independent["phases"] if x["phase"] == "formal" and x["input_tokens"] == 65536)
    if (phase["valid_requests"] != 32 or phase["output_tokens_per_request"] != 1024 or
            validated["detail_sha256"] not in phase["source_sha256"].values()):
        raise ValueError("Capture is missing its independent client receipt")
    start = validated["timing"]["SQLite_first_request_wall"]
    end = validated["timing"]["SQLite_last_request_wall"]
    if not start < cap["wall_start_ns"] / 1e9 <= cap["wall_end_ns"] / 1e9 < end:
        raise ValueError("Target replay was captured outside the formal client requests")
    bounds = phase["timestamps_s"]
    last_first = max(row["first_token"] for row in bounds) - min(row["start"] for row in bounds)

    trace, = export.rglob("trace_view.json")
    kernels = trace.with_name("kernel_details.csv")
    raw = trace.read_bytes()
    parsed = json.loads(raw)
    items = parsed if isinstance(parsed, list) else parsed["traceEvents"]
    index, = (i for i, e in enumerate(items) if e.get("ph") == "X" and e.get("cat") == "cpu_op"
              and e.get("name") == cap["marker"] and str(e.get("pid")) == str(cap["pid"]))
    marker = items[index]
    lo = micros(marker, "ts")
    hi = lo + micros(marker, "dur")
    launches = [(i, row) for i, row in enumerate(items)
                if row.get("ph") == "X" and row.get("name") == "AscendCL@aclmdlRIExecuteAsync"
                and marker["tid"] == row.get("tid") == row.get("args", {}).get("Thread Id")
                and lo <= micros(row, "ts") < micros(row, "ts") + micros(row, "dur") <= hi]
    if len(launches) != 1:
        raise ValueError(f"Expected one target graph launch within the worker marker, found {len(launches)}")
    (launch_index, launch), = launches
    executions = [(i, row) for i, row in enumerate(items) if row.get("ph") == "X"
                  and row.get("name") == "MODEL_EXECUTE" and row.get("args", {}).get("Task Type") == "MODEL_EXECUTE"]
    connection = launch["args"]["connection_id"]
    matches = [(i, row) for i, row in executions if row["args"].get("connection_id") == connection]
    if len(matches) != 1:
        raise ValueError("Expected one target graph execution for the linked connection")
    (execute_index, execute), = matches
    model = execute["args"]["Model Id"]
    if sum(row["args"].get("Model Id") == model for _, row in executions) != 1:
        raise ValueError("Ambiguous target graph model ID")
    dispatched = micros(execute, "ts")
    windows = defaultdict(list)
    calls = Counter()
    with kernels.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["Device_id"] != "0" or row["Model ID"] != str(model):
                continue
            begin = micros(row, "Start Time(us)")
            duration = micros(row, "Duration(us)")
            if begin < dispatched or duration <= 0:
                raise ValueError("Invalid target device interval")
            name = row["Name"]
            windows[name].append((begin, begin + duration))
            calls[name] += 1
    if not calls:
        raise ValueError("Target model ID has no linked device kernels")
    all_spans = [span for spans in windows.values() for span in spans]
    operators = sorted(({"name": name, "calls": calls[name], "union_ms": float(union(spans)) / 1000}
                        for name, spans in windows.items()), key=lambda row: -row["union_ms"])
    return {"scope": "A single rank-0 target graph replay. Kernel unions for different operators can overlap. "
                     "The profiler may perturb dispatch or end-to-end wall time.",
            "source_sha256": {"profile_capture": sha256(cap_path.read_bytes()).hexdigest(),
                              "trace": sha256(raw).hexdigest(), "kernel_csv": sha256(kernels.read_bytes()).hexdigest(),
                              "sqlite": sha256(sqlite.read_bytes()).hexdigest()},
            "graph_rows": 10, "active_requests": 2,
            "relative_to_client_submit_seconds": cap["wall_start_ns"] / 1e9 - start,
            "last_first_token_seconds": last_first,
            "marker_event": index, "launch_event": launch_index, "device_graph_event": execute_index,
            "connection_id": connection, "model_id": model, "linked_device_calls": sum(calls.values()),
            "kernel_union_ms": float(union(all_spans)) / 1000, "operators": operators[:20]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "export", "sqlite"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
