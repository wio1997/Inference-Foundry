#!/usr/bin/env python3
"""Split the two mapped SGLang 256K Prefill QLI windows by candidate mode."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re

from summarize_sglang_prefill_device_coverage import interval_union


KERNEL = "VllmAscendQuantLightningIndexerV2"
KERNEL_SOURCE = re.compile(r"kernel_details\.csv:(\d+) sha256=([a-f0-9]{64})")
MODE_NAMES = {1: "produce_candidates", 2: "reuse_candidates", 3: "direct_index"}
QUERY_SHAPE = "2048,32,128"
CANDIDATE_SHAPE = "2048,1,2048"
DEVICE_METRIC_FIELDS = ("aic_mac_time(us)", "aic_mte2_time(us)", "aiv_vec_time(us)", "aiv_mte2_time(us)")


def classify(record):
    inputs = record["Input Shapes"].strip('"').split(";")
    outputs = record["Output Shapes"].strip('"').split(";")
    input_types = record["Input Data Types"].split(";")
    if len(inputs) != 14 or len(outputs) != 3 or len(input_types) != 14:
        raise ValueError("Expected the mapped A3 candidate QLI signature")
    if inputs[0] != QUERY_SHAPE or outputs[0] != "2048,1,512":
        raise ValueError("Expected 2048 local query rows and token TopK 512")
    candidate_in, candidate_out = inputs[13], outputs[2]
    if not candidate_in and candidate_out == CANDIDATE_SHAPE:
        return 1
    if candidate_in == CANDIDATE_SHAPE and input_types[13] == "INT32" and not candidate_out:
        return 2
    if not candidate_in and not candidate_out:
        return 3
    raise ValueError("Unrecognized candidate tensor routing")


def read_window(device_path, kernel_path, step, reference, expected_kernel_digest):
    device_bytes = device_path.read_bytes()
    kernel_bytes = kernel_path.read_bytes()
    device_digest = hashlib.sha256(device_bytes).hexdigest()
    kernel_digest = hashlib.sha256(kernel_bytes).hexdigest()
    events = [json.loads(line) for line in device_bytes.splitlines() if line]
    context, = {
        (row["rank"], row["step"], row["clock"], row["batch"], tuple(row["request_ids"]))
        for row in events
    }
    rank, mapped_step, clock, _, _ = context
    if (rank, mapped_step) != (reference["rank"], step) or not clock:
        raise ValueError("The mapped profile does not belong to this window")
    if device_digest != reference["normalized_device_sha256"] or kernel_digest != expected_kernel_digest:
        raise ValueError("Device intervals or kernel CSV differ from the archived window")

    records = dict(enumerate(csv.DictReader(io.StringIO(kernel_bytes.decode("utf-8-sig"))), 2))
    intervals_by_mode = defaultdict(list)
    all_intervals = []
    qli_intervals = []
    calls = []
    seen_csv_records = set()
    for event in sorted(events, key=lambda row: row["start_ns"]):
        start, end = event["start_ns"], event["end_ns"]
        if event["phase"] != "device.activity" or not 0 <= start < end:
            raise ValueError("Expected normalized device activity intervals")
        all_intervals.append((start, end))
        if event["name"] != KERNEL:
            continue
        source, = KERNEL_SOURCE.findall(event["source"])
        csv_record, linked_digest = int(source[0]), source[1]
        if linked_digest != kernel_digest or csv_record in seen_csv_records:
            raise ValueError("Missing or duplicate original kernel row binding")
        seen_csv_records.add(csv_record)
        record = records[csv_record]
        if record["Name"] != KERNEL:
            raise ValueError("The original CSV names a different kernel")
        mode = classify(record)
        calls.append({
            "kernel_csv_record": csv_record,
            "mode": mode,
            "device_duration_ns": end - start,
            "cann_counter_time_ns": {
                field.removesuffix("(us)"): int(Decimal(record[field]) * 1000)
                for field in DEVICE_METRIC_FIELDS
            },
        })
        intervals_by_mode[mode].append((start, end))
        qli_intervals.append((start, end))

    if [call["mode"] for call in calls] != [3, 3, 3, 1, 2, 2, 2, 2]:
        raise ValueError("Candidate mode sequence differs from the sampled path")
    device_ns = interval_union(all_intervals)
    if device_ns != round(reference["matched_device_union_ms"] * 1e6):
        raise ValueError("Matched window union differs from the archived measurement")
    return {
        "step": step,
        "rank": rank,
        "normalized_device_sha256": device_digest,
        "kernel_csv_sha256": kernel_digest,
        "matched_device_union_ns": device_ns,
        "qli_union_ns": interval_union(qli_intervals),
        "modes": {
            name: {"calls": len(intervals_by_mode[mode]), "union_ns": interval_union(intervals_by_mode[mode])}
            for mode, name in MODE_NAMES.items()
        },
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-pair", type=Path, required=True)
    parser.add_argument("--first-reference", type=Path, required=True)
    parser.add_argument("--first-device", type=Path, required=True)
    parser.add_argument("--first-kernel-csv", type=Path, required=True)
    parser.add_argument("--last-device", type=Path, required=True)
    parser.add_argument("--last-kernel-csv", type=Path, required=True)
    args = parser.parse_args()
    pair = json.loads(args.window_pair.read_bytes())
    first_reference = json.loads(args.first_reference.read_bytes())
    first = read_window(
        args.first_device, args.first_kernel_csv, 1,
        first_reference["verified_intervals"], first_reference["evidence"]["kernel_csv_sha256"],
    )
    last = read_window(
        args.last_device, args.last_kernel_csv, 32,
        pair["last_window_verified_intervals"], pair["last_window_source"]["kernel_csv_sha256"],
    )
    for result in (first, last):
        comparison = pair["exact_name_activity_comparison"][str(result["step"])]
        count, duration_ms = comparison["matched_activity_counts_and_unions_ms"][KERNEL]
        if (len(result["calls"]), result["qli_union_ns"]) != (count, round(duration_ms * 1e6)):
            raise ValueError("The QLI union differs from the archived measurement")
        result["prior_prompt_tokens"] = comparison["prior_scheduled_prompt_tokens"]
        result["scheduled_tokens"] = comparison["scheduled_tokens_this_step"]

    print(json.dumps({
        "scope": "Ascend CANN device activity on two TP leaders in separate 256K SGLang diagnostic waves",
        "operator": KERNEL,
        "classification_source": "Final device input slot and third output slot in linked kernel CSV records",
        "cann_counter_scope": "Native CANN kernel CSV fields converted from microseconds; may overlap",
        "workload": pair["matched_workload"],
        "first_window": first,
        "last_window": last,
        "mode_union_delta_ns": {
            name: last["modes"][name]["union_ns"] - first["modes"][name]["union_ns"]
            for name in MODE_NAMES.values()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
