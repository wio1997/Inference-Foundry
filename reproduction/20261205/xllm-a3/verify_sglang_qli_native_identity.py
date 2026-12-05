#!/usr/bin/env python3
"""Trace the profiled SGLang QLI calls to the configured A3 device object."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re


STEPS = (1, 32)
KERNEL = "VllmAscendQuantLightningIndexerV2"
PROVIDER = "compat/vendor_strict_host_g2"


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def inspect_launches(stage, historical):
    symbol = historical["stable_interface_fields"]["kernelName"]
    readings = []
    for step in STEPS:
        launch_pointer = stage / "log" / f"prefill-device-step-{step}.txt"
        run = Path(launch_pointer.read_text().strip())
        runtime = run.parent.resolve()
        launch = (run / "launch.sh").read_bytes()
        command = launch.decode()
        if not run.resolve().is_relative_to(stage.resolve()):
            raise ValueError("The diagnostic run leaves the specified deployment stage")
        if f"{runtime}:/task" not in command or f"ASCEND_CUSTOM_OPP_PATH=/task/{PROVIDER}:" not in command:
            raise ValueError("The launcher does not put the expected mounted provider first")
        device_object, = (runtime / PROVIDER).rglob(historical["kernel_file"])
        metadata_bytes = device_object.with_suffix(".json").read_bytes()
        metadata = json.loads(metadata_bytes)
        object_sha = fingerprint(device_object.read_bytes())
        metadata_sha = fingerprint(metadata_bytes)
        if metadata["kernelName"] != symbol or metadata["binFileName"] != symbol:
            raise ValueError("The operator registration names another device object")
        if (object_sha, metadata_sha) != (historical["patched_o_sha256"], historical["patched_json_sha256"]):
            raise ValueError("The deployment does not use the archived replacement")
        if metadata["sha256"] != object_sha:
            raise ValueError("The registration hash does not match the mounted device object")
        image, = set(re.findall(r"sha256:[a-f0-9]{64}", command))
        readings.append({
            "step": step,
            "launch_sha256": fingerprint(launch),
            "readiness_sha256": fingerprint((run / "ready.json").read_bytes()),
            "image_id": image,
            "first_custom_opp": PROVIDER,
            "configured_symbol": symbol,
            "object_sha256": object_sha,
            "metadata_sha256": metadata_sha,
        })
    return readings


def csv_rows(raw):
    return enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 2)


def join_traced_calls(trace_stage, window, deployment):
    step = window["step"]
    profile, = trace_stage.glob(f"prefill{step}-offline.*")
    kernel_path, = profile.rglob("kernel_details.csv")
    task_path, = profile.rglob("task_time.csv")
    kernel_bytes = kernel_path.read_bytes()
    task_bytes = task_path.read_bytes()
    if fingerprint(kernel_bytes) != window["kernel_csv_sha256"]:
        raise ValueError("The kernel table differs from the previously attributed window")
    kernel_rows = dict(csv_rows(kernel_bytes))
    task_by_identity = defaultdict(list)
    for record_id, row in csv_rows(task_bytes):
        identity = (
            row["Device_id"], row["stream_id"], row["task_id"], row["kernel_type"],
            Decimal(row["task_start(us)"]), Decimal(row["task_time(us)"]),
        )
        task_by_identity[identity].append((record_id, row["kernel_name"]))

    traced = []
    for call in window["calls"]:
        kernel_record = call["kernel_csv_record"]
        row = kernel_rows[kernel_record]
        duration = Decimal(row["Duration(us)"])
        if row["Name"] != KERNEL or int(duration * 1000) != call["device_duration_ns"]:
            raise ValueError("The kernel row does not match the measured QLI interval")
        if int(row["Device_id"]) != window["rank"]:
            raise ValueError("The row belongs to a different logical device")
        identity = (
            row["Device_id"], row["Stream ID"], row["Task ID"], row["Accelerator Core"],
            Decimal(row["Start Time(us)"]), duration,
        )
        (task_record, symbol), = task_by_identity[identity]
        if not re.fullmatch(re.escape(deployment["configured_symbol"]) + r"_\d+", symbol):
            raise ValueError("The observed Ascend task names a different kernel")
        traced.append({
            "mode": call["mode"], "kernel_csv_record": kernel_record,
            "task_csv_record": task_record, "task_id": int(row["Task ID"]),
            "observed_symbol": symbol,
        })
    return {
        **deployment, "rank": window["rank"], "kernel_details_sha256": fingerprint(kernel_bytes),
        "task_time_sha256": fingerprint(task_bytes), "traced_calls": traced,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    deploy = sub.add_parser("deployment")
    deploy.add_argument("--stage", type=Path, required=True)
    deploy.add_argument("--historical-build", type=Path, required=True)
    trace = sub.add_parser("trace")
    trace.add_argument("--trace-stage", type=Path, required=True)
    trace.add_argument("--mode-receipt", type=Path, required=True)
    trace.add_argument("--deployment-receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "deployment":
        result = inspect_launches(args.stage, json.loads(args.historical_build.read_bytes()))
    else:
        mode_receipt = json.loads(args.mode_receipt.read_bytes())
        launches = {run["step"]: run for run in json.loads(args.deployment_receipt.read_bytes())}
        result = {
            "scope": "Configured OPP object and the complete native task symbols of the bound QLI calls",
            "join": ["logical device", "stream ID", "task ID", "core type", "device start", "duration"],
            "windows": [
                join_traced_calls(args.trace_stage, mode_receipt[key], launches[step])
                for step, key in zip(STEPS, ("first_window", "last_window"))
            ],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
