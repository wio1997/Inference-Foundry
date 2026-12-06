"""Bind Ascend graph replay kernels through the actual launch connection and Model ID."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from map_member_profile import scheduler_membership
from summarize_sglang_prefill_device_coverage import interval_union


def time_us(event, field):
    return Decimal(str(event[field]).strip())


def analyze(scheduler_path, trace_path, kernel_path):
    scheduler = scheduler_path.read_bytes()
    member, *_ = scheduler_membership([(i, json.loads(line)) for i, line in enumerate(scheduler.splitlines(), 1)])
    assert member["mode"] == "decode"
    raw = trace_path.read_bytes()
    document = json.loads(raw)
    events = document if isinstance(document, list) else document["traceEvents"]
    marker_index, = [i for i,e in enumerate(events)
                     if e.get("ph")=="X" and e.get("cat")=="cpu_op" and e.get("name")==member["name"]]
    marker = events[marker_index]
    marker_start = time_us(marker, "ts")
    marker_finish = marker_start + time_us(marker, "dur")
    launches = []
    executes = []
    for i,event in enumerate(events):
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        if event.get("name") == "MODEL_EXECUTE" and args.get("Task Type") == "MODEL_EXECUTE":
            executes.append((i, event))
        if (event.get("name")=="AscendCL@aclmdlRIExecuteAsync" and event.get("tid")==marker["tid"]
                and args.get("Thread Id")==marker["tid"]
                and marker_start <= time_us(event,"ts") < time_us(event,"ts")+time_us(event,"dur") <= marker_finish):
            launches.append((i,event))
    if not launches:
        raise ValueError("No same-thread graph launch contained by the validated request marker")
    all_windows = []
    reports = []
    with kernel_path.open() as src:
        kernels = list(csv.DictReader(src))
    for host_i,host in launches:
        cid=host["args"]["connection_id"]
        matches = [(i, event) for i, event in executes if event["args"].get("connection_id") == cid]
        if len(matches) != 1:
            raise ValueError(f"Non-unique device graph execution for connection {cid}")
        device_i, device = matches[0]
        model=device["args"]["Model Id"]
        if sum(e["args"].get("Model Id")==model for _,e in executes)!=1:
            raise ValueError(f"Model ID {model} was executed more than once in the raw capture")
        dispatched=time_us(device,"ts")
        by_name=defaultdict(list)
        windows=[]
        for row in kernels:
            if row["Device_id"]!=str(member["rank"]) or row["Model ID"]!=str(model):
                continue
            start=Decimal(row["Start Time(us)"].strip())
            elapsed=Decimal(row["Duration(us)"].strip())
            if start < dispatched or elapsed <= 0:
                raise ValueError(f"Model {model} contains activity outside its unique replay")
            span=start,start+elapsed
            by_name[row["Name"]].append(span)
            windows.append(span)
        if not windows:
            raise ValueError(f"No device activity for uniquely verified replay {model}")
        all_windows.extend(windows)
        leaders=sorted(
            ({"name":name,"calls":len(spans),"union_ms":float(interval_union(spans)/1000)}
             for name,spans in by_name.items()),
            key=lambda row:(-row["union_ms"],row["name"]),
        )
        reports.append(dict(model_id=model,connection_id=cid,host_index=host_i,device_index=device_i,
                            kernel_count=len(windows),union_ms=float(interval_union(windows)/1000),
                            span_ms=float((max(b for _,b in windows)-min(a for a,_ in windows))/1000),
                            leaders=leaders[:10]))
    return {
        "scope": "Ascend replay launches uniquely bound by connection ID and model ID. Roles are unlabelled.",
        "rank":member["rank"],"request_step":member["step"],"native_step":member["scheduler_step"],
        "marker_index":marker_index,"raw_graphs":reports,
        "all_graph_kernel_union_ms":float(interval_union(all_windows)/1000),
        "scheduler_sha256": sha256(scheduler).hexdigest(),
        "trace_sha256": sha256(raw).hexdigest(),
        "kernel_table_sha256": sha256(kernel_path.read_bytes()).hexdigest(),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scheduler","trace","kernels"):
        parser.add_argument(name,type=Path)
    config=parser.parse_args()
    print(json.dumps(analyze(config.scheduler,config.trace,config.kernels),indent=2))
