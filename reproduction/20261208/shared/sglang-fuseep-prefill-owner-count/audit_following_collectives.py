"""Attribute verified following-batch collectives to CANN's exported time fields."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path
import re

from audit_following_prefill_device import coverage_us
from map_member_profile import checksum, event_args, link_activities, load_trace, time_us

FIELDS = ("Elapse Time(ms)", "Transit Time(ms)", "Wait Time(ms)", "Synchronization Time(ms)", "Idle Time(ms)")


def timed_records(payload):
    records = defaultdict(list)
    for step in payload.values():
        for key, detail in step.get("collective", {}).items():
            if not isinstance(detail, dict) or "Communication Time Info" not in detail:
                continue
            name, separator, connection = key.rpartition("@")
            if separator and connection.isdecimal():
                records[name].append((connection, detail))
    return records


def audit(directory, report_file, expected_device):
    trace = directory / "trace_view.json"
    kernels = directory / "kernel_details.csv"
    comm = directory / "communication.json"
    source = json.loads(report_file.read_bytes())
    trace_sha, events = load_trace(trace)
    if (trace_sha, checksum(kernels)) != (source["trace_sha256"], source["kernel_csv_sha256"]):
        raise ValueError("The device export is not the one in the checked attribution receipt")
    marker = events[source["marker_event"]]
    if marker["name"] != source["capture"]["marker"]:
        raise ValueError("The marker does not bind the device receipt")
    with kernels.open(encoding="utf-8-sig", newline="") as raw:
        _, linked = link_activities(events, marker, enumerate(csv.DictReader(raw), 2), expected_device)
    if len(linked) != source["activity_count"]["verified_against_kernel_csv"]:
        raise ValueError("The verified flow count changed")
    data = timed_records(json.loads(comm.read_bytes()))
    grouped = defaultdict(list)
    candidates = 0
    for index, witness in linked.items():
        event = events[index]
        name = event["name"]
        pattern = re.fullmatch(r"hcom_([A-Za-z]+)__(\d+)_.*", name)
        if not pattern:
            continue
        candidates += 1
        connection = event_args(event).get("connection_id")
        if not str(connection).isdecimal():
            continue
        left, duration = time_us(event, "ts"), time_us(event, "dur")
        matches = []
        for export_group, detail in data.get(name, []):
            record = detail["Communication Time Info"]
            if (abs(Decimal(str(record["Start Timestamp(us)"])) - left) <= Decimal("1")
                    and abs(Decimal(str(record["Elapse Time(ms)"])) * 1000 - duration) <= Decimal("1")
                    and all(k in record for k in FIELDS)):
                matches.append((export_group, record))
        if len(matches) != 1:
            continue
        export_group, record = matches[0]
        native = event_args(event)
        dimensions = (native.get("rank_size"), native.get("data_type"), native.get("count"))
        grouped[(*pattern.groups(), *dimensions)].append(
            (left, duration, record, events[witness[0]]["name"], export_group)
        )
    if not grouped:
        raise ValueError("No verified collective matched the communication export")
    summaries = []
    for (kind, series, ranks, dtype, count), rows in sorted(grouped.items(), key=lambda group: -sum(r[1] for r in group[1])):
        sums = {key: sum(float(row[key]) for _, _, row, _, _ in rows) for key in FIELDS}
        summaries.append({"op": kind, "export_series": series, "rank_size": ranks, "dtype": dtype,
                          "element_count": count, "events": len(rows),
                          "export_group_tags": sorted({group for _, _, _, _, group in rows}),
                          "union_ms": coverage_us((left, left + duration) for left, duration, _, _, _ in rows) / 1e3,
                          "time_field_sums_ms": sums, "host_launch_names": dict(Counter(op for _, _, _, op, _ in rows))})
    return {
        "scope": "Only activities that satisfy marker, host launch, direct device flow, kernel CSV "
                 "and exactly one communication record by name and device interval. Export group tags and device connection IDs differ. "
                 "Elapsed sums can overlap and do not name the root cause of an idle field.",
        "marker": source["capture"]["marker"], "device_id": expected_device,
        "communication_sha256": checksum(comm), "trace_sha256": trace_sha,
        "kernel_csv_sha256": source["kernel_csv_sha256"], "candidate_hcom_activities": candidates,
        "matched_hcom_activities": sum(row["events"] for row in summaries),
        "export_series": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--device-id", default="4")
    values = parser.parse_args()
    print(json.dumps(audit(values.directory, values.report, values.device_id), indent=2))
