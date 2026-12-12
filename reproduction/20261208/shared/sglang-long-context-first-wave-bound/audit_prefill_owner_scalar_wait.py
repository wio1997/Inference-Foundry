"""Measure the receive-histogram scalar-read signature in a bounded device trace."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from audit_following_prefill_device import coverage_us
from map_member_profile import CSV_FIELDS, lane, link_activities, load_trace, time_us


def intervals(rows):
    result = []
    for left, right in sorted(rows):
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def audit(mapping, trace, kernels):
    raw = mapping.read_bytes()
    recorded = json.loads(raw)
    td, events = load_trace(trace)
    assert recorded["trace_sha256"] == td
    assert recorded["kernel_csv_sha256"] == sha256(kernels.read_bytes()).hexdigest()
    marker = events[recorded["marker_event"]]
    assert marker["name"] == recorded["capture"]["marker"]
    lo = time_us(marker, "ts")
    hi = lo + time_us(marker, "dur")
    host = []
    for event in events:
        if (not isinstance(event, dict) or event is marker or event.get("ph") != "X"
                or event.get("cat") != "cpu_op" or lane(event) != lane(marker)):
            continue
        start = time_us(event, "ts")
        end = start + time_us(event, "dur")
        if lo <= start < end <= hi:
            host.append((start, end, event["name"]))
    host.sort()
    matches = []
    scalar = []
    for i, (start, end, name) in enumerate(host):
        if name != "aten::item":
            continue
        scalar.append((start, end))
        before = [label for _, _, label in host[max(0, i - 5):i]]
        after = [label for _, _, label in host[i + 1:i + 3]]
        if ("aclnnReduceSum" in before and "aclnnMax" in before
                and after == ["aten::_local_scalar_dense", "aten::zeros_like"]):
            matches.append((start, end))
    assert matches
    with kernels.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        assert CSV_FIELDS <= set(reader.fieldnames or ())
        counts, linked = link_activities(events, marker, enumerate(reader, 2), recorded["verified_device_id"])
    assert dict(counts) == recorded["activity_count"]
    device = []
    for index in linked:
        start = time_us(events[index], "ts")
        end = start + time_us(events[index], "dur")
        if start < end:
            device.append((start, end))
    merged = intervals(device)
    overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in intervals(matches) for c, d in merged)
    matched_us = coverage_us(matches)
    return {
        "scope": "One prefill host marker. The sequence matches the loaded wrapper's receive-capacity read. Device coverage includes linked activities only. This analysis does not establish removable wall time.",
        "mapped_sha256": sha256(raw).hexdigest(), "host_marker_ms": float(hi - lo) / 1000,
        "scalar_reads": len(scalar), "scalar_read_coverage_ms": coverage_us(scalar) / 1000,
        "receive_capacity_signature_count": len(matches), "receive_capacity_signature_ms": matched_us / 1000,
        "signature_overlaps_linked_device_ms": float(overlap) / 1000,
        "signature_without_linked_device_ms": (matched_us - float(overlap)) / 1000,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mapping", "trace", "kernels"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
