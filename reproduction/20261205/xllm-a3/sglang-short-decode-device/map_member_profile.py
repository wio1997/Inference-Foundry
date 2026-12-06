"""Verify one marked TP0 host forward and map up to five directly linked Ascend device activities."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, DecimalException
import hashlib
import json
from pathlib import Path
import re

from import_device import load_trace, scaled_time, unique_fields, valid_id
from sglang_scheduler_trace import RID_FORMAT


DEVICE_PROCESSES = {"Ascend Hardware", "Communication"}
CSV_FIELDS = {"Device_id", "Model ID", "Task ID", "Stream ID", "Name", "Start Time(us)", "Duration(us)"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def event_args(event):
    args = event.get("args")
    return args if isinstance(args, dict) else {}


def lane(event):
    pair = event.get("pid"), event.get("tid")
    return pair if all(valid_id(value) for value in pair) else None


def time_us(event, name):
    return scaled_time(event.get(name), 1)


def task_number(value):
    if type(value) in (int, str):
        match = re.fullmatch(r"[0-9]{1,20}", str(value).strip())
        if match:
            return int(match[0])
    return None


def activity_identity(event, process):
    args = event_args(event)
    if process == "Communication":
        model = task_number(args.get("model id"))
        if model is not None and task_number(args.get("connection_id")) is not None:
            return model, None, None
        return None
    model = task_number(args.get("Model Id"))
    task = task_number(args.get("Task Id"))
    stream = task_number(args.get("Physic Stream Id"))
    if None not in (model, task, stream) and stream == task_number(event.get("tid")):
        return model, task, stream
    return None


def link_activities(events, marker, kernels, device_id):
    lower = time_us(marker, "ts")
    upper = lower + time_us(marker, "dur")
    host_lane = lane(marker)
    if not host_lane or upper <= lower or marker.get("cat") != "cpu_op":
        raise ValueError("invalid host member marker lane, duration or category")
    markers = []
    launches, flow_parts, device_events, process_names = (defaultdict(list) for _ in range(4))
    finishes_at = Counter()
    for event in events:
        if (isinstance(event, dict) and event.get("ph") == "M" and event.get("name") == "process_name"
                and valid_id(event.get("pid"))):
            value = event_args(event).get("name")
            if isinstance(value, str):
                process_names[event["pid"]].append(value)
    device_processes = {pid: names[0] for pid, names in process_names.items()
                        if len(set(names)) == 1 and names[0] in DEVICE_PROCESSES}
    if host_lane[0] in device_processes:
        raise ValueError("host member marker uses a device process")

    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        phase = event.get("ph")
        event_lane = lane(event)
        if phase == "X" and event_lane is not None:
            if event_lane[0] in device_processes:
                device_events[event_lane, time_us(event, "ts")].append((index, event))
            elif event_lane == host_lane and event.get("cat") == "cpu_op":
                start = time_us(event, "ts")
                name = event.get("name")
                if isinstance(name, str) and name.startswith(("PD_member/", "Mixed_member/")):
                    if event is not marker:
                        markers.append((start, start + time_us(event, "dur")))
                elif lower <= start < upper:
                    launches[start].append((index, event))
        if event.get("cat") == "async_npu" and phase in {"s", "t", "f"}:
            flow_id = task_number(event.get("id"))
            if flow_id is not None:
                flow_parts[flow_id].append((index, event))
            if phase == "f" and event_lane and event_lane[0] in device_processes:
                finishes_at[event_lane, time_us(event, "ts")] += 1

    csv_rows = defaultdict(list)
    expected_device = task_number(device_id)
    if expected_device is None:
        raise ValueError("expected a nonnegative decimal device ID")
    for index, row in kernels:
        if task_number(row.get("Device_id")) != expected_device:
            continue
        model = task_number(row.get("Model ID"))
        task = task_number(row.get("Task ID"))
        stream = task_number(row.get("Stream ID"))
        if model is None or (None in (task, stream) and (row.get("Task ID"), row.get("Stream ID")) != ("N/A", "N/A")):
            continue
        start = scaled_time(row.get("Start Time(us)"), 1)
        csv_rows[start, row.get("Name"), (model, task, stream)].append((index, row))

    counts = Counter()
    linked = {}
    for flow_id, parts in flow_parts.items():
        # The supported TorchNPU exporter emits an unscoped torch_to_npu
        # start/finish pair. Any reuse or intermediate endpoint is ambiguous.
        if len(parts) != 2 or {event["ph"] for _, event in parts} != {"s", "f"}:
            continue
        if any(event.get("name") != "torch_to_npu" or event.get("bp") != "e"
               or "id2" in event or "scope" in event for _, event in parts):
            continue
        (s_index, start), (f_index, finish) = sorted(parts, key=lambda part: part[1]["ph"] != "s")
        if start["id"] != finish["id"]:
            continue
        start_us = time_us(start, "ts")
        finish_us = time_us(finish, "ts")
        finish_position = lane(finish), finish_us
        candidates = device_events[finish_position]
        if lane(start) == host_lane and lower <= start_us < upper:
            counts["starts_in_host_step"] += 1
        if finish_us < start_us or len(candidates) != 1 or finishes_at[finish_position] != 1:
            continue
        index, activity = candidates[0]
        if lane(start) != host_lane or not lower <= start_us < upper:
            continue
        counts["unique_device_x_matches"] += 1
        host_candidates = launches[start_us]
        if len(host_candidates) != 1:
            continue
        launch_index, launch = host_candidates[0]
        launch_end = start_us + time_us(launch, "dur")
        if (not start_us < launch_end <= upper
                or any(start_us < other_end and other_start < launch_end for other_start, other_end in markers)):
            continue
        counts["unique_contained_host_launches"] += 1
        identity = activity_identity(activity, device_processes[activity["pid"]])
        matches = csv_rows[finish_us, activity.get("name"), identity]
        if len(matches) != 1:
            continue
        csv_index, kernel = matches[0]
        if abs(time_us(activity, "dur") - scaled_time(kernel.get("Duration(us)"), 1)) > Decimal("0.01"):
            continue
        linked[index] = launch_index, s_index, f_index, flow_id, csv_index
    counts["verified_against_kernel_csv"] = len(linked)
    return counts, linked


def scheduler_membership(rows):
    matches = [(i, row) for i, row in rows if row.get("source") == "profile_member.py/marker-recorded"
               and row.get("phase") == "profiler.member"]
    if len(matches) != 1:
        raise ValueError("expected exactly one TP0 scheduler member marker")
    line_number, member = matches[0]
    request_ids = member.get("request_ids")
    if not isinstance(request_ids, list) or len(request_ids) != 1 or not isinstance(request_ids[0], str):
        raise ValueError("expected one target alias in the member marker")
    alias = request_ids[0]
    role = member.get("role")
    room, step, native, batch = (member.get(k) for k in ("bootstrap_room", "step", "scheduler_step", "batch_size"))
    clock = member.get("clock")
    rank = member.get("rank")
    if (member.get("scope") != "batch" or not RID_FORMAT.fullmatch(alias)
            or not isinstance(clock, str) or not clock.strip()
            or any(type(value) is not int for value in (rank, step, native, batch))
            or rank < 0 or step < 1 or native < 0 or batch < 1):
        raise ValueError("invalid target member identity")
    if role is None:
        dp_rank = member.get("dp_rank")
        if room is not None or type(dp_rank) is not int or rank != 4 * dp_rank:
            raise ValueError("invalid mixed target or TP group leader")
        mode = member.get("mode")
        if mode == "prefill":
            if step not in (1, 32) or member.get("scheduled_tokens") != 8192:
                raise ValueError("invalid mixed Prefill chunk")
        elif mode == "decode":
            if step < 8 or batch != 4 or member.get("global_extend_for_profile") is not False:
                raise ValueError("expected a pure C4 Decode batch")
        else:
            raise ValueError("invalid mixed profile mode")
        expected_marker = f"Mixed_member/{mode}/{alias}/TP{rank}/step{step}/iter{native}"
    else:
        if role not in ("prefill", "decode") or member.get("mode") != role or rank != 0 or type(room) is not int or room < 0:
            raise ValueError("invalid P/D target or TP0 rank")
        expected_marker = f"PD_member/{role}/{room}/{alias}/TP0/step{step}/iter{native}"
    if member.get("name") != expected_marker:
        raise ValueError("member marker name does not match scheduler identity")
    identity = ("clock", "scope", "role", "rank", "pp_rank", "dp_rank", "bootstrap_room",
                "step", "mode", "batch_size", "request_ids", "global_extend_for_profile")
    same = [(i, row) for i, row in rows if all(member.get(k) == row.get(k) for k in identity)]
    runs = [(i, r) for i, r in same if r.get("phase") == "scheduler.run_batch" and r.get("scheduler_step") == native]
    workers = [(i, r) for i, r in same if r.get("phase") == "worker.forward_call"
               and r.get("scheduler_step", native) == native]
    if len(runs) != 1 or len(workers) != 1:
        raise ValueError("could not verify unique target run_batch and forward membership")
    run_line, run = runs[0]
    worker_line, worker = workers[0]
    if role is None and member.get("mode") == "decode" and run.get("graph_flag") is not True:
        raise ValueError("the captured Decode batch has no positive graph replay evidence")
    stamps = [run.get("start_ns"), worker.get("start_ns"), member.get("start_ns"),
              member.get("end_ns"), worker.get("end_ns"), run.get("end_ns")]
    if (any(type(value) is not int or value < 0 for value in stamps)
            or stamps != sorted(stamps) or stamps[2] == stamps[3]):
        raise ValueError("member marker interval must be contained by its worker and scheduler run")
    return member, line_number, worker_line, run_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduler", type=Path, required=True, help="Raw TP0 scheduler JSONL, with optional -sSLOT")
    parser.add_argument("--trace", type=Path, required=True, help="Raw TP0 ASCEND_PROFILER_OUTPUT/trace_view.json")
    parser.add_argument("--kernels", type=Path, help="Ascend kernel_details.csv (default: beside trace)")
    parser.add_argument("--device-id", required=True, help="Verified Device_id value for this TP0 export")
    parser.add_argument("--limit", type=int, default=5, help="Maximum mapped samples (default: 5)")
    parser.add_argument("--map", type=Path, required=True, help="New JSONL map accepted by import_device.py")
    args = parser.parse_args()
    if not args.device_id.isascii() or not args.device_id.isdecimal() or args.limit < 1:
        parser.error("expected a decimal device ID and a positive sample limit")
    try:
        with args.scheduler.open(encoding="utf-8-sig") as stream:
            rows = [(i, json.loads(line, object_pairs_hook=unique_fields))
                    for i, line in enumerate(stream, 1) if line.strip()]
        if any(not isinstance(row, dict) for _, row in rows):
            raise ValueError("scheduler JSONL must contain one object per line")
        member, member_line, worker_line, run_line = scheduler_membership(rows)
        trace_sha, events = load_trace(args.trace)
        markers = [(i, event) for i, event in enumerate(events)
                   if isinstance(event, dict) and event.get("ph") == "X"
                   and event.get("cat") == "cpu_op" and event.get("name") == member["name"]]
        if len(markers) != 1:
            raise ValueError("could not find unique named marker in profiler CPU events")
        marker_index, event = markers[0]
        role = member.get("role")
        filename = re.fullmatch(r"scheduler-(?:(prefill|decode)-)?([0-9]+)(?:-s[0-9]+)?", args.scheduler.stem)
        if filename is None or filename[1] != role:
            raise ValueError("unexpected scheduler filename or role mismatch")
        pid = int(filename[2])
        if str(event.get("pid")) != str(pid):
            raise ValueError("scheduler PID and profiler marker PID differ")
        kernels_path = args.kernels or args.trace.with_name("kernel_details.csv")
        with kernels_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if (not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames))
                    or not CSV_FIELDS <= set(reader.fieldnames)):
                raise ValueError("kernel CSV is missing required identity and timing columns")
            counts, linked = link_activities(events, event, enumerate(reader, 2), args.device_id)
        if not linked:
            raise ValueError("no device activity passed host launch, direct flow and CSV identity checks")
        source = checksum(args.scheduler)
        kernel_sha = checksum(kernels_path)
        mapped = []
        for index, (launch, start, finish, flow_id, csv_row) in list(linked.items())[:args.limit]:
            evidence = (
                f"{args.scheduler.name} sha256={source} lines {member_line},{worker_line},{run_line} "
                f"room={member.get('bootstrap_room')} native_iter={member['scheduler_step']} "
                f"-> marker #{marker_index} -> host launch #{launch} -> async_npu.s #{start} "
                f"id={flow_id} -> .f #{finish} -> device X #{index} "
                f"& {kernels_path.name}:{csv_row} sha256={kernel_sha}"
            )
            record = dict(trace_sha256=trace_sha, event_index=index, clock=f"npu-{role or 'mixed'}",
                          rank=member["rank"], step=member["step"], batch=f"{role or 'mixed'}-{pid}-{member['scheduler_step']}",
                          request_ids=member["request_ids"], batch_size=member["batch_size"], source=evidence)
            if role is not None:
                record.update(role=role, bootstrap_room=member["bootstrap_room"])
            mapped.append(record)
        with args.map.open("x", encoding="utf-8") as output:
            for row in mapped:
                print(json.dumps(row), file=output)
    except (OSError, EOFError, ValueError, TypeError, csv.Error, RecursionError, DecimalException) as exc:
        parser.exit(2, f"Member mapping failed: {exc}\n")
    print(json.dumps({"role": member.get("role", "mixed"), "room": member.get("bootstrap_room"), "host_marker": member["name"],
                      "trace_sha256": trace_sha, "kernel_csv_sha256": kernel_sha,
                      "counts": counts, "importable_examples": len(mapped)}))


if __name__ == "__main__":
    main()
