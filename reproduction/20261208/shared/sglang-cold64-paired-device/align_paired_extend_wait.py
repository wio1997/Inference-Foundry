"""Project active device work into same-step owner-count Idle windows."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from audit_following_device_exclusive import cover
from map_member_profile import checksum, event_args, link_activities, load_trace, time_us


SOURCE = "325c769846e97bc342dc48f9c4406889716f3279bc322328830cfca430aecf50"


def role_activities(job, role, receipt):
    view, = (job / "device-analysis" / role / "offline").rglob("trace_view.json")
    table = view.with_name("kernel_details.csv")
    digest, events = load_trace(view)
    assert digest == receipt["trace_sha256"] and checksum(table) == receipt["kernel_csv_sha256"]
    marker = events[receipt["marker_event"]]
    sample = receipt["capture"]
    assert marker["name"] == sample["marker"] and str(marker["pid"]) == str(sample["pid"])
    with table.open(encoding="utf-8-sig", newline="") as source:
        rows = dict(enumerate(csv.DictReader(source), 2))
        _, linked = link_activities(events, marker, rows.items(), receipt["verified_device_id"])
    assert len(linked) == receipt["activity_count"]["verified_against_kernel_csv"]
    marker_start = time_us(marker, "ts")
    host_start = Decimal(sample["host_start_ns"]) / 1000
    host_duration = Decimal(sample["host_end_ns"] - sample["host_start_ns"]) / 1000
    duration_error = abs(time_us(marker, "dur") - host_duration)
    assert duration_error < 1000, (role, duration_error)
    skew = host_start - marker_start
    spans = []
    for i, witness in linked.items():
        event = events[i]
        start, duration = time_us(event, "ts") + skew, time_us(event, "dur")
        if duration > 0:
            raw = rows[witness[-1]]
            geometry = (event["name"], raw["Input Shapes"].strip('"'), raw["Input Formats"], raw["Input Data Types"])
            spans.append((start, start + duration, event, geometry))
    return spans, skew, duration_error


def overlap(active, idle):
    clipped = []
    for left, right in idle:
        for start, end, event, _ in active:
            a, b = max(start, left), min(end, right)
            if a < b:
                clipped.append((a, b, event["name"]))
    combined, operators = cover(clipped)
    return combined, operators


def selected_shapes(active, idle):
    spans, activity_counts = [], Counter()
    for start, end, event, geometry in active:
        if event["name"] not in ("aclnnMatmul_MatMulV3Common_MatMulV3", "SparseFlashMla"):
            continue
        cuts = [(max(start, left), min(end, right)) for left, right in idle if start < right and end > left]
        spans.extend((left, right, geometry) for left, right in cuts)
        activity_counts[geometry] += bool(cuts)
    _, by_shape = cover(spans)
    result = []
    for key, duration in by_shape.most_common(12):
        name, shapes, formats, dtypes = key
        result.append({"operator": name, "input_shapes": shapes, "input_formats": formats, "input_dtypes": dtypes,
                       "overlap_ms": float(duration) / 1000, "matched_activities": activity_counts[key]})
    return result


def audit(job):
    raw = (job / "paired-device-audit.json").read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    body = json.loads(raw)
    active, idle = (body["device"][role] for role in ("active", "idle"))
    group_active, group_idle = (
        next(row for row in receipt["cann_collectives"]["export_series"]
             if (row["op"], row["rank_size"], row["dtype"], row["element_count"]) == ("allReduce", 16, "INT32", 17))
        for receipt in (active, idle)
    )
    assert group_active["export_series"] == group_idle["export_series"]
    assert group_active["export_group_tags"] == group_idle["export_group_tags"]
    assert group_active["events"] == group_idle["events"] == 20
    assert group_idle["time_field_sums_ms"]["Idle Time(ms)"] == group_idle["time_field_sums_ms"]["Elapse Time(ms)"]
    activity, active_offset, active_error = role_activities(job, "active", active)
    waiting, idle_offset, idle_error = role_activities(job, "idle", idle)
    residual = abs(active_offset - idle_offset)
    assert residual < 1000, residual

    pattern = "hcom_allReduce__" + group_idle["export_series"] + "_"
    idle_windows = sorted((left, right) for left, right, event, _ in waiting
                          if event["name"].startswith(pattern) and str(event_args(event).get("count")) == "17")
    assert len(idle_windows) == 20
    assert all(a[1] <= b[0] for a, b in zip(idle_windows, idle_windows[1:]))
    idle_total = sum(end - start for start, end in idle_windows)
    assert abs(float(idle_total) / 1000 - group_idle["union_ms"]) < 0.001
    combined, active_operators = overlap(activity, idle_windows)
    error = max(residual, active_error, idle_error) + 1
    bounded = [(left + error, right - error) for left, right in idle_windows if left + error < right - error]
    conservative, _ = overlap(activity, bounded)
    return {
        "scope": "One active rank versus one Idle rank in the same native step. Active coverage is an overlap through per-role host-marker projection. Unmatched time remains unexplained.",
        "source_sha256": SOURCE, "step": body["step"],
        "idle_owner_collective_union_ms": float(idle_total) / 1000,
        "relative_marker_clock_residual_us": float(residual),
        "host_marker_duration_residual_us": [float(active_error), float(idle_error)],
        "active_linked_overlap_ms": float(combined["union"]) / 1000,
        "active_overlap_after_shrinking_idle_boundaries_ms": float(conservative["union"]) / 1000,
        "active_overlap_with_multiple_operator_names_ms": float(combined["overlapping_names"]) / 1000,
        "active_exclusive_operator_overlap": [{"operator": name, "overlap_ms": float(value) / 1000}
                                              for name, value in active_operators.most_common(20)],
        "projection_and_sparse_attention_shapes": selected_shapes(activity, idle_windows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(parser.parse_args().job), indent=2, allow_nan=False))
