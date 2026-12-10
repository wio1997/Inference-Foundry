"""Measure simultaneous and exclusive activity for one request-bound device capture."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from map_member_profile import CSV_FIELDS, link_activities, load_trace, time_us


def cover(spans):
    events = defaultdict(Counter)
    for begin, end, name in spans:
        assert begin < end
        events[begin][name] += 1
        events[end][name] -= 1
    active = Counter()
    previous = None
    totals = dict(union=Decimal(0), overlapping_names=Decimal(0))
    single = Counter()
    for stamp, changes in sorted(events.items()):
        if active:
            delta = stamp - previous
            totals["union"] += delta
            if len(active) == 1:
                single[next(iter(active))] += delta
            else:
                totals["overlapping_names"] += delta
        for key, value in changes.items():
            active[key] += value
            assert active[key] >= 0
            if not active[key]:
                del active[key]
        previous = stamp
    assert not active
    assert sum(single.values()) + totals["overlapping_names"] == totals["union"]
    return totals, single


def analyze(mapped_path, view, kernels):
    body = json.loads(mapped_path.read_bytes())
    capture = body["capture"]
    trace_pin, events = load_trace(view)
    assert trace_pin == body["trace_sha256"] and sha256(kernels.read_bytes()).hexdigest() == body["kernel_csv_sha256"]
    marker = events[body["marker_event"]]
    assert marker["name"] == capture["marker"]
    with kernels.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        assert CSV_FIELDS <= set(reader.fieldnames or ())
        _, matched = link_activities(events, marker, enumerate(reader,2),str(body["verified_device_id"]))
    assert len(matched) == body["activity_count"]["verified_against_kernel_csv"]
    processes = {row["pid"]:row["args"].get("name") for row in events
                 if isinstance(row,dict) and row.get("ph")=="M" and row.get("name")=="process_name"
                 and isinstance(row.get("args"),dict)}
    spans = []
    class_spans = []
    calls = Counter()
    for index in matched:
        row = events[index]
        name = row["name"]
        comm = processes.get(row["pid"])=="Communication" or re.search(
            r"hccl|all.?to.?all|all.?gather|all.?reduce|reduce.?scatter",name,re.I)
        category = "communication" if comm else "other"
        start, duration=(time_us(row,key) for key in ("ts","dur"))
        end = start + duration
        if start < end:
            spans.append((start,end,(category,name)))
            class_spans.append((start,end,category))
            calls[(category,name)] += 1
    union, name_exclusive = cover(spans)
    classes, class_exclusive = cover(class_spans)
    assert union["union"] == classes["union"]
    assert abs(float(union["union"]) - body["device_union_us"]["any"]) < .001
    return {
        "scope":"Clock duration on a single correlated device. Exclusive coverage means only one activity name or category was observed in that interval. It does not identify a serial critical path, potential savings, or device-free gaps.",
        "source_mapped_sha256":sha256(mapped_path.read_bytes()).hexdigest(),
        "capture":capture,"recorded_activity_union_us":float(union["union"]),
        "overlapping_names_us":float(union["overlapping_names"]),
        "overlapping_classes_us":float(classes["overlapping_names"]),
        "exclusive_classes_us":{key:float(value) for key,value in class_exclusive.items()},
        "exclusive_operators_us":[{"class":key[0],"operator":key[1],"exclusive_us":float(value),
                                   "matched_activities":calls[key]}
                                  for key,value in name_exclusive.most_common()],
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("mapped_path","view","kernels"):
        parser.add_argument(name,type=Path)
    print(json.dumps(analyze(**vars(parser.parse_args())),indent=2))
