"""Map a bounded next-batch profile to its scheduler relation and device activities."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

from map_member_profile import CSV_FIELDS, checksum, link_activities, load_trace, time_us


def coverage_us(spans):
    end = None
    total = 0
    for left, right in sorted(spans):
        total += max(0, right - (left if end is None else max(left, end)))
        end = right if end is None else max(end, right)
    return float(total)


def read_relation(scheduler, capture):
    rows = [json.loads(line) for line in scheduler.read_text().splitlines() if line.strip()]
    closed, = (row for row in rows if row["phase"] == "capture.status")
    if closed["name"] != "target finished; host capture closed" or closed["dropped_events"]:
        raise ValueError("The previous-request scope was not closed")
    if (closed["rank"], closed["dp_rank"], closed["clock"], closed["request_id"]) != (
        capture["rank"], capture["dp_rank"], capture["clock"], capture["related_previous_request"]
    ):
        raise ValueError("Capture relation points to the wrong request or scheduler clock")
    matches = [(number, row) for number, row in enumerate(rows, 1) if row["phase"] == "scheduler.result_wait"
               and row["step"] == capture["previous_request_step"]
               and row["scheduler_step"] == capture["previous_native_step"]
               and row.get("following_scheduler_step") == capture["following_native_step"]]
    line, parent = matches[0] if len(matches) == 1 else (None, None)
    if not parent or not (
        parent["following_global_extend"] is True and parent["following_batch_mode"] == capture["mode"]
        and parent["following_extend_tokens"] == capture["local_tokens"]
    ):
        raise ValueError("Expected one matching scheduler following-batch relation")
    start, end = capture["host_start_ns"], capture["host_end_ns"]
    if not any(sub["start_ns"] <= start < end <= sub["end_ns"] for sub in parent["following_worker_calls"]):
        raise ValueError("The sampled host marker is outside the related worker call")
    return line


def analyse(status, scheduler, trace, kernels, device_id):
    capture = json.loads(status.read_bytes())
    if not capture.get("profiler_stopped") or not capture.get("marker_closed"):
        raise ValueError("Expected a closed profile with a recorded CPU marker")
    member_line = read_relation(scheduler, capture)
    td, events = load_trace(trace)
    candidates = [(i, x) for i, x in enumerate(events) if isinstance(x, dict) and x.get("ph") == "X"
                  and isinstance(x.get("name"), str) and x["name"].startswith("Following_extend/")]
    if len(candidates) != 1:
        raise ValueError("The device trace does not contain a unique following Extend marker")
    mark_index, marker = candidates[0]
    pid = re.fullmatch(r"scheduler-(\d+)", scheduler.stem)
    if marker["name"] != capture["marker"] or pid is None or str(marker.get("pid")) != pid[1]:
        raise ValueError("The device marker does not bind the scheduler PID and matching batch")
    with kernels.open(encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source)
        if not table.fieldnames or not CSV_FIELDS <= set(table.fieldnames):
            raise ValueError("The exported CSV lacks native activity identity")
        counts, linked = link_activities(events, marker, enumerate(table, 2), device_id)
    if not linked:
        raise ValueError("No kernel passed both direct flow and CSV identity checks")

    declared = {x["pid"]: x["args"].get("name") for x in events if isinstance(x, dict)
                and x.get("ph") == "M" and x.get("name") == "process_name" and isinstance(x.get("args"), dict)}
    spans = defaultdict(list)
    names = Counter()
    evidence = []
    for index, (launch, start, finish, flow, csv_line) in linked.items():
        event = events[index]
        name = event["name"]
        label = "communication" if (declared.get(event["pid"]) == "Communication"
                  or re.search(r"hccl|all.?to.?all|all.?gather|all.?reduce|reduce.?scatter", name, re.I)) else "other"
        left = time_us(event, "ts")
        duration = time_us(event, "dur")
        spans[label].append((left, left + duration))
        names[(label, name)] += float(duration)
        if len(evidence) < 12:
            evidence.append({"device_event": index, "host_launch": launch, "flow_start": start,
                             "flow_end": finish, "flow_id": flow, "kernel_csv_line": csv_line})
    return {"scope": "One related next-batch device profile. Coverage includes only uniquely linked activities; "
                     "the remaining time does not establish device inactivity.",
            "marker_event": mark_index, "scheduler_relation_line": member_line,
            "capture": capture, "trace_sha256": td, "kernel_csv_sha256": checksum(kernels),
            "scheduler_sha256": checksum(scheduler), "verified_device_id": device_id,
            "activity_count": dict(counts), "device_union_us": {
                **{label: coverage_us(value) for label, value in spans.items()},
                "any": coverage_us([span for value in spans.values() for span in value])},
            "operator_duration_sums_us": [{"class": label, "name": name, "total_us": total}
                                         for (label, name), total in names.most_common(20)],
            "evidence_indices": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("status", "scheduler", "trace", "kernels"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device-id", required=True)
    print(json.dumps(analyse(**vars(parser.parse_args())), indent=2))
