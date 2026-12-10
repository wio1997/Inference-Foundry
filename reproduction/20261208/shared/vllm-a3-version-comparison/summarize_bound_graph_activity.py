"""Measure kernel overlap within a validated single-device graph capture."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


def activity(intervals):
    events = defaultdict(Counter)
    for name, start, stop in intervals:
        if not name or not start.is_finite() or not stop.is_finite() or start >= stop:
            raise ValueError("Invalid kernel activity interval")
        events[start][name] += 1
        events[stop][name] -= 1
    active = Counter()
    union = Decimal(0)
    by_name = Counter()
    exclusive = Counter()
    previous = min(events)
    for at, delta in sorted(events.items()):
        duration = at - previous
        if active:
            union += duration
            for name in active:
                by_name[name] += duration
            if len(active) == 1:
                exclusive[next(iter(active))] += duration
        for name, change in delta.items():
            active[name] += change
            if active[name] == 0:
                del active[name]
            elif active[name] < 0:
                raise ValueError("Unbalanced kernel start and end events")
        previous = at
    if active:
        raise ValueError("Unclosed kernel intervals")
    return union, by_name, exclusive, max(events) - min(events)


def summarize_graph(expected, rows):
    if not rows or len(rows) != expected["kernel_count"]:
        raise ValueError("Kernel count differs from the graph validated by the worker marker")
    union, by_name, exclusive, span = activity(rows)
    if not isclose(float(union / 1000), expected["union_ms"], abs_tol=1e-6):
        raise ValueError("Kernel union differs from the original graph receipt")
    if not isclose(float(span / 1000), expected["span_ms"], abs_tol=1e-6):
        raise ValueError("Kernel span differs from the original graph receipt")
    calls = Counter(name for name, _, _ in rows)
    return {
        "model_id": expected["model_id"],
        "kernel_count": len(rows),
        "kernel_union_ms": float(union / 1000),
        "kernel_span_ms": float(span / 1000),
        "unoccupied_inside_kernel_span_ms": float((span - union) / 1000),
        "concurrent_different_kernel_names_ms": float((union - sum(exclusive.values())) / 1000),
        "kernel_names": [
            {"name": name, "calls": calls[name], "union_ms": float(by_name[name] / 1000),
             "only_active_name_ms": float(exclusive[name] / 1000)}
            for name in sorted(calls, key=lambda key: (-by_name[key], key))
        ],
    }


def summarize(receipt_file, kernel_file):
    raw = receipt_file.read_bytes()
    verified = json.loads(raw)
    kernel_digest = sha256(kernel_file.read_bytes()).hexdigest()
    if kernel_digest != verified["kernel_table_sha256"]:
        raise ValueError("Kernel table does not match the validated graph receipt")
    if "raw_graphs" in verified:
        device = str(verified["rank"])
        phases = {"worker_forward": verified["raw_graphs"]}
    else:
        device = str(verified["device_id"])
        phases = {key: group["graphs"] for key, group in verified["phases"].items()}
    model_ids = [str(graph["model_id"]) for graphs in phases.values() for graph in graphs]
    if not model_ids or len(model_ids) != len(set(model_ids)):
        raise ValueError("Expected a unique physical execution for each recorded model ID")
    rows = defaultdict(list)
    models = set(model_ids)
    with kernel_file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] not in models or row["Device_id"] != device:
                continue
            start = Decimal(row["Start Time(us)"].strip())
            length = Decimal(row["Duration(us)"].strip())
            rows[row["Model ID"]].append((row["Name"], start, start + length))
    return {
        "scope": "对已校验单步的每张设备图，拆开同名内核并集、其它名称重叠，以及首末内核间空白。",
        "device_id": int(device),
        "graph_receipt_sha256": sha256(raw).hexdigest(),
        "kernel_table_sha256": kernel_digest,
        "phases": {phase: [summarize_graph(graph, rows[str(graph["model_id"])]) for graph in graphs]
                   for phase, graphs in phases.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_file", type=Path)
    parser.add_argument("kernel_file", type=Path)
    print(json.dumps(summarize(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
