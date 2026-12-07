"""Summarize one device clock per native xLLM Ascend capture."""

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import csv
import json
from pathlib import Path

from summarize_sglang_prefill_device_coverage import interval_union


CSV_SCHEMAS = (
    ("Name", "Start Time(us)", "Duration(us)"),
    ("Op Name", "Task Start Time(us)", "Task Duration(us)"),
)


def category(name):
    name = name.lower()
    if "quantlightningindexer" in name:
        return "native_indexer"
    if "sparseflashmla" in name or "attention" in name:
        return "attention"
    if "dispatchffncombine" in name or ("mega" in name and "moe" in name):
        return "fused_moe"
    if any(word in name for word in ("hccl", "allreduce", "allgather", "alltoall", "reducescatter")):
        return "collectives"
    return "other"


def summarize(files):
    devices = defaultdict(list)
    sources = {}
    for file in files:
        checksum = sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
        sources[file.name] = checksum.hexdigest()
        with file.open(newline="") as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or ())
            matching = [schema for schema in CSV_SCHEMAS if {"Device_id", *schema} <= columns]
            if len(matching) != 1:
                raise ValueError(f"Unrecognized Ascend timing report: {file.name}")
            name_column, start_column, duration_column = matching[0]
            for row in reader:
                device = row["Device_id"]
                start = Decimal(row[start_column].strip())
                duration = Decimal(row[duration_column].strip())
                if not start.is_finite() or not duration.is_finite() or start < 0 or duration < 0:
                    raise ValueError("Invalid Ascend device interval")
                if duration:
                    name = row[name_column]
                    group = "collectives" if row.get("Task Type") == "COMMUNICATION" else category(name)
                    devices[device].append((name, group, start, start + duration))
    if len(devices) != 1:
        raise ValueError("Expected one device clock in one rank capture")
    device, items = next(iter(devices.items()))
    names, groups = defaultdict(list), defaultdict(list)
    for name, group, left, right in items:
        names[name].append((left, right))
        groups[group].append((left, right))
    span = max(b for _, _, _, b in items) - min(a for _, _, a, _ in items)
    return {
        "scope": "One device clock. Category unions may overlap. Fused MoE may contain internal communication.",
        "device_id": device,
        "activity_count": len(items),
        "profile_activity_span_ms": float(span / 1000),
        "profile_activity_union_ms": float(interval_union((a, b) for _, _, a, b in items) / 1000),
        "categories": {k: {"calls": len(v), "union_ms": float(interval_union(v) / 1000)}
                       for k, v in groups.items()},
        "operator_leaders": sorted(
            ({"op": k, "calls": len(v), "union_ms": float(interval_union(v) / 1000)}
             for k, v in names.items()), key=lambda row: (-row["union_ms"], row["op"]),
        )[:25],
        "kernel_csv_sha256": sources,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tables", type=Path, nargs="+")
    args = cli.parse_args()
    print(json.dumps(summarize(args.tables), indent=2))
