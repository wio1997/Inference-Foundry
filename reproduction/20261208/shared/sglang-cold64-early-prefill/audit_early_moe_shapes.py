"""Describe the actual MoE calls linked to the profiled active Prefill step."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from audit_following_device_exclusive import cover
from map_member_profile import checksum, link_activities, load_trace, time_us


OPERATORS = {"DispatchFFNCombine", "MegaMoe"}


def audit(bound, export):
    evidence = json.loads(bound.read_bytes())["device"]
    view, = export.rglob("trace_view.json")
    kernel_csv = view.with_name("kernel_details.csv")
    trace_sha, events = load_trace(view)
    if trace_sha != evidence["trace_sha256"] or checksum(kernel_csv) != evidence["kernel_csv_sha256"]:
        raise ValueError("Use the same member export as the linked Prefill receipt")
    marker = events[evidence["marker_event"]]
    if marker["name"] != evidence["capture"]["marker"]:
        raise ValueError("Profile marker changed")
    with kernel_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = dict(enumerate(csv.DictReader(file), 2))
    _, linked = link_activities(events, marker, rows.items(), evidence["verified_device_id"])
    shapes = Counter()
    spans = []
    for event_id, (_, _, _, _, line) in linked.items():
        event = events[event_id]
        name = event["name"]
        shape = rows[line]["Input Shapes"].strip('"') if name in OPERATORS else ""
        key = name, shape
        duration = time_us(event, "dur")
        if duration > 0:
            begin = time_us(event, "ts")
            spans.append((begin, begin + duration, key))
            if name in OPERATORS:
                shapes[key] += 1
    _, exclusive = cover(spans)
    if {key[0] for key in shapes} != OPERATORS:
        raise ValueError("Expected both expert implementations in the selected step")
    return {"scope": "One linked active Prefill step. Input shapes are the actual CANN kernel-row shapes. "
                     "Exclusive device time excludes overlapping linked operators and shapes.",
            "source_sha256": {"bound_receipt": checksum(bound), "trace": trace_sha,
                              "kernel_csv": evidence["kernel_csv_sha256"]},
            "calls": [{"operator": name, "input_shapes": shape, "linked_calls": n,
                       "exclusive_ms": float(exclusive[name, shape]) / 1e3}
                      for (name, shape), n in sorted(shapes.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bound", type=Path)
    parser.add_argument("export", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
