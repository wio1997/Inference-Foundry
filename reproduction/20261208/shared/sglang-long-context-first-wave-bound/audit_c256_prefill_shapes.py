"""Summarize the actual input shapes of the selected large prefill operators."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from map_member_profile import CSV_FIELDS, link_activities, load_trace


OPERATORS = {"DispatchFFNCombine", "SparseFlashMla", "VllmAscendQuantLightningIndexerV2"}


def analyze(mapping, trace, kernels):
    raw = mapping.read_bytes()
    evidence = json.loads(raw)
    trace_sha, events = load_trace(trace)
    assert evidence["trace_sha256"] == trace_sha
    assert evidence["kernel_csv_sha256"] == sha256(kernels.read_bytes()).hexdigest()
    marker = events[evidence["marker_event"]]
    assert marker["name"] == evidence["capture"]["marker"]
    with kernels.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        assert CSV_FIELDS | {"Input Shapes"} <= set(reader.fieldnames or ())
        rows = list(reader)
    counts, linked = link_activities(events, marker, enumerate(rows, 2), evidence["verified_device_id"])
    assert dict(counts) == evidence["activity_count"]
    groups = defaultdict(list)
    for _, _, _, _, csv_line in linked.values():
        row = rows[csv_line - 2]
        name = row["Name"]
        if name in OPERATORS:
            first = row["Input Shapes"].strip('"').split(";")[0]
            groups[name, first].append(float(row["Duration(us)"]) / 1000)
    assert {name for name, _ in groups} == OPERATORS
    return {"scope": "One linked prefill step on one device. Durations are per group sums, and overlapping calls may be counted in multiple groups.",
            "mapped_sha256": sha256(raw).hexdigest(), "kernel_csv_sha256": evidence["kernel_csv_sha256"],
            "linked_operator_groups": [{"operator": name, "first_input_shape": shape, "calls": len(times),
                                        "total_task_duration_ms": sum(times), "median_task_duration_ms": median(times)}
                                       for (name, shape), times in sorted(groups.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mapping", "trace", "kernels"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(**vars(args)), indent=2, allow_nan=False))
