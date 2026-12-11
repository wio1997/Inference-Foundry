"""Tie both device exports to one adjacent Decode/Extend handoff."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from audit_cold64_extend_handoff import QUALITY, native_steps
from audit_following_collectives import audit as collectives
from audit_following_device_exclusive import cover
from map_member_profile import CSV_FIELDS, checksum, link_activities, load_trace, time_us


def device(sample, export, output):
    view, = export.rglob("trace_view.json")
    kernels = view.with_name("kernel_details.csv")
    observed_device = str(sample["tp"])
    trace_sha, events = load_trace(view)
    marker_index, = (i for i, event in enumerate(events) if isinstance(event, dict)
                     and event.get("ph") == "X" and event.get("name") == sample["marker"])
    marker = events[marker_index]
    assert str(marker["pid"]) == str(sample["pid"])
    with kernels.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        assert CSV_FIELDS <= set(rows.fieldnames or ())
        counts, linked = link_activities(events, marker, enumerate(rows, 2), observed_device)
    assert linked

    processes = {event["pid"]: event["args"].get("name") for event in events if isinstance(event, dict)
                 and event.get("ph") == "M" and event.get("name") == "process_name"
                 and isinstance(event.get("args"), dict)}
    durations = Counter()
    spans, categories = [], []
    activity_witnesses = []
    for i, (launch, first, last, flow, line) in linked.items():
        event = events[i]
        name = event["name"]
        is_comm = processes.get(event["pid"]) == "Communication" or re.search(
            r"hccl|all.?to.?all|all.?gather|all.?reduce|reduce.?scatter", name, re.I,
        )
        category = "communication" if is_comm else "other"
        start, duration = time_us(event, "ts"), time_us(event, "dur")
        if duration > 0:
            spans.append((start, start + duration, (category, name)))
            categories.append((start, start + duration, category))
            durations[(category, name)] += 1
        if len(activity_witnesses) < 12:
            activity_witnesses.append({"device_event": i, "host_launch": launch, "flow_start": first,
                                       "flow_end": last, "flow_id": flow, "kernel_csv_line": line})
    union, exclusive = cover(spans)
    class_union, by_class = cover(categories)
    assert union["union"] == class_union["union"]
    report = {
        "capture": sample, "marker_event": marker_index, "activity_count": dict(counts),
        "trace_sha256": trace_sha, "kernel_csv_sha256": checksum(kernels), "verified_device_id": observed_device,
        "device_activity_union_ms": float(union["union"]) / 1e3,
        "exclusive_class_ms": {key: float(value) / 1e3 for key, value in by_class.items()},
        "exclusive_operators": [{"category": label, "operator": name, "exclusive_ms": float(value) / 1e3,
                                  "activities": durations[(label, name)]}
                                 for (label, name), value in exclusive.most_common(20)],
        "activity_witnesses": activity_witnesses,
    }
    mapped = output / "mapped.json"
    mapped.write_text(json.dumps(report, indent=2) + "\n")
    if view.with_name("communication.json").is_file():
        try:
            report["cann_collectives"] = collectives(view.parent, mapped, observed_device)
        except ValueError as error:
            report["cann_collective_binding_error"] = str(error)
    return report


def select_pair(base):
    grouped = defaultdict(dict)
    for path in sorted(base.glob("prof-*/capture.json")):
        sample = json.loads(path.read_bytes())
        if not (sample.get("profile_stopped") and sample.get("matched_forward_iter")):
            continue
        role = sample["role"]
        assert role in ("active", "idle") and role not in grouped[sample["step"]]
        grouped[sample["step"]][role] = (path, sample)
    for step in sorted(grouped):
        roles = grouped[step]
        if set(roles) != {"active", "idle"}:
            continue
        active, idle = (roles[role][1] for role in ("active", "idle"))
        if (active["global_tokens"] == idle["global_tokens"]
                and active["role_dps"] == idle["role_dps"] == [active["dp"], idle["dp"]]):
            return roles
    raise ValueError("No closed active and idle profiles share the same native step and DP geometry")


def audit(job, tools):
    assert (job / "diagnostic.exit").read_text().strip() == "0"
    stage = Path((job / "candidate.path").read_text().strip())
    assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    phase, = (row for row in json.loads(accepted.read_bytes())["phase_checks"] if row["phase"] == "formal")
    anchor = json.loads((accepted.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    requests, receipt = formal(accepted, load, 65536)
    submit = sorted(row[0] for row in requests.values())
    cut = submit[16]
    base = stage / "runtime/paired-device"
    arm = json.loads((base / "arm.json").read_bytes())

    samples = {role: sample for role, (_, sample) in select_pair(base).items()}
    for sample in samples.values():
        assert sample["step"] >= arm["min_native_step"]
        assert cut <= sample["host_start_ns"] / 1e9 < sample["host_end_ns"] / 1e9
        assert abs((sample["wall_host_start_ns"] - sample["host_start_ns"]) / 1e9 - offset) < 0.01
    active, idle = (samples[role] for role in ("active", "idle"))
    assert active["step"] == idle["step"] and active["role_dps"] == idle["role_dps"] == [active["dp"], idle["dp"]]
    assert active["global_tokens"] == idle["global_tokens"]
    assert active["global_tokens"][active["dp"]] == 8192 and idle["global_tokens"][idle["dp"]] == 0

    clock = phase["SQLite_timestamp_contract"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    groups, _ = native_steps(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"], offset)
    group, = (group for group in groups if group[0]["step"] == active["step"])
    for role, sample in samples.items():
        row = group[sample["dp"]]
        assert row["tp"] == sample["tp"] and row["mode"] == sample["local_mode"]
        assert row["chosen_ns"] <= sample["host_start_ns"] < sample["host_end_ns"] <= row["worker_return_ns"]
    output = job / "device-analysis"
    return {
        "scope": "Simultaneous role capture for one native handoff. Device spans are per-export activity coverage; the instrumentation can affect cross-rank timing.",
        "accepted_phases_sha256": receipt, "server_log_sha256": sha256(log).hexdigest(),
        "step": active["step"], "seconds_after_first_refill": min(s["host_start_ns"] for s in samples.values()) / 1e9 - cut,
        "additional_profile_count": len(list(base.glob("prof-*/capture.json"))) - len(samples),
        "profile_start_spread_ms": abs(active["host_start_ns"] - idle["host_start_ns"]) / 1e6,
        "host_observed": group,
        "device": {role: device(sample, output / role / "offline", output / role) for role, sample in samples.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tools", type=Path)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    if args.select_only:
        stage = Path((args.job / "candidate.path").read_text().strip())
        paths = select_pair(stage / "runtime/paired-device")
        print(json.dumps({role: str(path.parent) for role, (path, _) in paths.items()}, indent=2))
    else:
        print(json.dumps(audit(args.job, args.tools), indent=2, allow_nan=False))
