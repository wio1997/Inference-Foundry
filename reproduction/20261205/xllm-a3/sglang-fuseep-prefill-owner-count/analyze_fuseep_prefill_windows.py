"""Compare the verified early and late 256K SGLang FuseEP device windows."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median, quantiles


COUNTERS = (
    "Duration(us)", "Wait Time(us)", "aicore_time(us)", "aic_mac_time(us)", "aic_mte1_time(us)",
    "aic_mte2_time(us)", "aic_fixpipe_time(us)", "aiv_time(us)", "aiv_vec_time(us)",
    "aiv_mte2_time(us)", "aiv_mte3_time(us)", "cube_utilization(%)",
)


def inspect(normalized, kernel_csv, step, rank):
    raw = normalized.read_bytes()
    kernel_digest = sha256(kernel_csv.read_bytes()).hexdigest()
    with kernel_csv.open(newline="") as stream:
        kernel_rows = list(csv.DictReader(stream))
    device_rows = map(json.loads, raw.splitlines())
    targets = sorted((row for row in device_rows if row["name"] == "DispatchFFNCombine"),
                     key=lambda row: row["start_ns"])
    assert len(targets) == 40
    chosen = []
    for row in targets:
        assert row["rank"] == rank and row["step"] == step
        cell, digest = re.search(r"kernel_details.csv:(\d+) sha256=([a-f0-9]{64})", row["source"]).groups()
        assert digest == kernel_digest and int(cell) >= 2
        event = kernel_rows[int(cell) - 2]
        assert event["Name"] == row["name"]
        assert abs(float(event["Duration(us)"]) * 1000 - (row["end_ns"] - row["start_ns"])) < 2
        chosen.append(event)
    shapes = {row["Input Shapes"] for row in chosen}
    blks = {(int(row["Block Num"]), int(row["Mix Block Num"])) for row in chosen}
    assert len(shapes) == len(blks) == 1
    values = {field: [float(row[field]) for row in chosen] for field in COUNTERS}
    return {
        "step": step, "rank": rank, "normalized_sha256": sha256(raw).hexdigest(), "csv_sha256": kernel_digest,
        "calls": len(chosen), "input_shapes": shapes.pop(), "block_and_mix_block": blks.pop(),
        "duration_us_by_launch_order": values["Duration(us)"],
        "counters": {field: {"median": median(samples), "sum": sum(samples),
                             "p95": quantiles(samples, n=100, method="inclusive")[94]}
                     for field, samples in values.items() if field != "cube_utilization(%)"},
        "cube_utilization_percent_median": median(values["cube_utilization(%)"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first_events", "first_csv", "last_events", "last_csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    early = inspect(args.first_events, args.first_csv, 1, 4)
    late = inspect(args.last_events, args.last_csv, 32, 8)
    assert early["input_shapes"] == late["input_shapes"]
    delta = [last - first for first, last in zip(early["duration_us_by_launch_order"],
                                               late["duration_us_by_launch_order"])]
    print(json.dumps({
        "windows": [early, late],
        "late_calls_slower_at_same_launch_ordinal": sum(change > 0 for change in delta),
        "launches": len(delta),
        "sample_scope": "Two CANN device windows on different TP leaders; launch ordinal does not identify the reason.",
    }, indent=2))
