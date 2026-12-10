"""Bind vLLM's marked worker calls to unique Ascend graph executions."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from import_device import load_trace
from summarize_sglang_prefill_device_coverage import interval_union


PHASES = {"execute_model": "TASK18_vllm128_execute_model", "sample_tokens": "TASK18_vllm128_sample_tokens"}


def span(event):
    start = Decimal(str(event["ts"]))
    return start, start + Decimal(str(event["dur"]))


def analyze(member_file, trace_file, kernels_file):
    raw = member_file.read_bytes()
    member = json.loads(raw)
    assert member["status"] == "paired execute and sample captured" and "stop_error" not in member
    assert member["local_running_requests"] == 4 and min(member["computed_token_offsets"]) >= 131104
    trace_sha, trace = load_trace(trace_file)
    ranged = [event for event in trace if isinstance(event, dict) and event.get("ph") == "X"]
    executions = defaultdict(list)
    for event in ranged:
        args = event.get("args", {})
        if event.get("name") == "MODEL_EXECUTE" and args.get("Task Type") == "MODEL_EXECUTE":
            executions[str(args["connection_id"])].append(event)
    models = defaultdict(list)
    for entries in executions.values():
        for event in entries:
            models[str(event["args"]["Model Id"])].append(event)

    with kernels_file.open() as src:
        kernels = defaultdict(list)
        for row in csv.DictReader(src):
            if row["Device_id"] == str(member["device_id"]):
                kernels[row["Model ID"]].append(row)
    reports, all_windows = {}, []
    for phase, label in PHASES.items():
        marker, = (event for event in ranged if event.get("cat") == "cpu_op" and event.get("name") == label)
        assert str(marker["pid"]) == str(member["pid"])
        start, finish = span(marker)
        # CANN assigns the ACL lane a synthetic PID while retaining the worker's
        # OS TID, both as the event's thread and in the recorded call arguments.
        launches = [event for event in ranged
                    if event.get("name") == "AscendCL@aclmdlRIExecuteAsync"
                    and str(event.get("tid")) == str(marker["tid"])
                    and str(event.get("args", {}).get("Thread Id")) == str(marker["tid"])
                    and start <= span(event)[0] < span(event)[1] <= finish]
        reports[phase] = {"host_marker_ms": float((finish - start) / 1000), "graphs": []}
        for launch in launches:
            connection = str(launch["args"]["connection_id"])
            execution, = executions[connection]
            model = str(execution["args"]["Model Id"])
            assert len(models[model]) == 1, f"Model ID {model} has multiple executions"
            dispatched = Decimal(str(execution["ts"]))
            by_name = defaultdict(list)
            for row in kernels[model]:
                t = Decimal(row["Start Time(us)"].strip())
                duration = Decimal(row["Duration(us)"].strip())
                assert t >= dispatched and duration > 0
                by_name[row["Name"]].append((t, t + duration))
            windows = [window for timing in by_name.values() for window in timing]
            assert windows, f"No active kernels for verified graph {model}"
            all_windows.extend(windows)
            leaders = sorted(
                ({"name": name, "calls": len(spans), "union_ms": float(interval_union(spans) / 1000)}
                 for name, spans in by_name.items()),
                key=lambda row: (-row["union_ms"], row["name"]),
            )
            reports[phase]["graphs"].append({
                "model_id": model, "connection_id": connection,
                "kernel_count": len(windows), "union_ms": float(interval_union(windows) / 1000),
                "span_ms": float((max(end for _, end in windows) - min(start for start, _ in windows)) / 1000),
                "leading_kernel_groups": leaders[:10],
            })
    assert reports["execute_model"]["graphs"]
    return {
        "scope": "One local four-request Decode step at a pinned device; Graph launches bound by marker and connection ID.",
        "member_sha256": sha256(raw).hexdigest(), "trace_sha256": trace_sha,
        "kernel_table_sha256": sha256(kernels_file.read_bytes()).hexdigest(),
        "device_id": member["device_id"], "worker_rank": member["worker_rank"],
        "computed_token_offsets": member["computed_token_offsets"],
        "draft_proposals_per_request": member["draft_proposals_per_request"],
        "all_graph_kernel_union_ms": float(interval_union(all_windows) / 1000),
        "phases": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("member_file", "trace_file", "kernels_file"):
        parser.add_argument(field, type=Path)
    print(json.dumps(analyze(**vars(parser.parse_args())), indent=2))
