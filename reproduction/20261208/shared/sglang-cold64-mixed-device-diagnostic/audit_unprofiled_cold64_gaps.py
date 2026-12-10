"""Compare all four TP ranks on mixed gaps outside the profiled worker call."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def audit(job, reference, adapter, interval_tools, following_tools, formal_reader, timeline_reader):
    base=run_path(str(adapter))
    common=run_path(str(interval_tools))
    follow=run_path(str(following_tools))
    formal=run_path(str(formal_reader))["formal"]
    load_times=run_path(str(timeline_reader))["load_times"]
    stage,target,streams,receipt,_=base["match_request"](job,reference,formal,load_times)
    assert follow["clocks_align"](job/"clock-proof.json",stage)
    directory=stage/"runtime/request-trace"
    traces={}
    for path in sorted(directory.glob("scheduler-*.jsonl")):
        rows=[json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        terminal,=(r for r in rows if r["phase"]=="capture.status")
        assert terminal["name"]=="target finished; host capture closed"
        assert not terminal["dropped_events"] and terminal["request_id"]==target["target_request_id"]
        rank=terminal["rank"]
        traces[rank]=[r for r in rows if r["phase"]=="scheduler.result_wait"]
    assert len(traces)==4 and {r["dp_rank"] for rs in traces.values() for r in rs}=={min(traces)//4}

    # The observed following call encloses profiler setup and teardown. Exclude
    # its full overlap, not only the inner device worker marker interval.
    perturbed=[]
    for path in sorted(directory.glob("following-device-*.json")):
        profile=json.loads(path.read_bytes())
        rows=[r for r in traces[profile["rank"]]
              if r.get("following_scheduler_step")==profile["following_native_step"]]
        result,=rows
        assert result["start_ns"]<=profile["host_start_ns"]<profile["host_end_ns"]<=result["end_ns"]
        perturbed.append((result["start_ns"],result["end_ns"],profile["following_native_step"]))

    gaps=common["mixed_gaps"](streams,target["input_sha256"])
    origin=min(row[0] for row in streams.values())
    limit=base["JOINT_MIXED_GAP_CAP_S"]
    selected=[g for g in gaps if g[1]-g[2]>=limit]
    outcomes,excluded=[],[]
    for _,right,mixed,active in selected:
        left_ns,right_ns=round(mixed*1e9),round(right*1e9)
        event={
            "elapsed_s":mixed-origin,"mixed_ms":(right-mixed)*1e3,"producing_clients":active,
        }
        modified=[step for begin,end,step in perturbed if max(left_ns,begin)<min(right_ns,end)]
        if modified:
            excluded.append({**event,"profiled_native_steps":modified})
            continue
        choices={}
        for rank,rows in sorted(traces.items()):
            scope=follow["following_overlaps"](rows,left_ns,right_ns,common["union_ns"])
            best=max(scope["observations"],key=lambda row:row.get("following_worker_overlap_ms",0),default={})
            choices[rank]={
                "mode":base["row_modes"](best),"native_step":best.get("following_native_step"),
                "worker_overlap_ms":best.get("following_worker_overlap_ms",0),
                "result_wait_overlap_ms":scope["result_wait_union_ms"],
                "copy_before":best.get("copy_before"),"copy_after":best.get("copy_after"),
            }
        labels={v["mode"] for v in choices.values()}
        steps={v["native_step"] for v in choices.values()}
        event["agreement"] = (next(iter(labels)) if len(labels)==len(steps)==1 and None not in steps
                              else "ranks_differ")
        outcomes.append({**event,"ranks":choices})
    counts=Counter(row["agreement"] for row in outcomes)
    return {
        "scope":"Directly profiled following-call overlap is excluded. Residual runtime and profiling carryover are not controlled. These are observations on one traced request, not all clients or physical device time.",
        "trace_formal_receipt_sha256":receipt,
        "clock_proof_sha256":sha256((job/"clock-proof.json").read_bytes()).hexdigest(),
        "joint_gap_threshold_ms":limit*1e3,"qualifying_gaps":len(selected),
        "excluded_profile_overlaps":excluded,"same_following_native_step_and_mode_counts":dict(counts),
        "median_remaining_gap_ms":median(row["mixed_ms"] for row in outcomes) if outcomes else None,
        "gaps_without_direct_profile_overlap":outcomes,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("job","reference","adapter","interval_tools","following_tools","formal_reader","timeline_reader"):
        cli.add_argument(name,type=Path)
    print(json.dumps(audit(**vars(cli.parse_args())),indent=2))
