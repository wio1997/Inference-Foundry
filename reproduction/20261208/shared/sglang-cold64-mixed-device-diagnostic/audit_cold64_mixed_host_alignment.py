"""Link cold-64K merged client gaps to the matching request's host and device evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


INPUT_TOKENS = 65536
QUALITY_SHA256 = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
JOINT_MIXED_GAP_CAP_S = 0.33510452865446444


def client_receipt(stage, formal, load_times):
    receipt, = (stage/"runtime/results/sglang").glob("*/accepted_phases.json")
    return formal(receipt,load_times,INPUT_TOKENS)


def match_request(job, reference, formal, load_times):
    stage=Path((job/"candidate.path").read_text().strip()).resolve(strict=True)
    target_raw=(job/"cold64-mixed-gap-trace-target.json").read_bytes()
    target=json.loads(target_raw)
    binding=json.loads((stage/"rid-binding.json").read_bytes())
    assert target["input_tokens"]==INPUT_TOKENS
    assert binding["target_request_id"]==target["target_request_id"]
    assert binding["replay_matches"]["warmup"]["matches"]==0
    assert binding["replay_matches"]["formal"]["matches"]==1
    previous,before=client_receipt(reference,formal,load_times)
    streams,after=client_receipt(stage,formal,load_times)
    assert before==target["measurement_receipt_sha256"]
    assert streams.keys()==previous.keys() and len(streams)==32
    key=target["input_sha256"]
    assert key in streams
    for arm in (reference,stage):
        assert sha256((arm/"fixed-answer-65536.json").read_bytes()).hexdigest()==QUALITY_SHA256
    return stage,target,streams,after,sha256(target_raw).hexdigest()


def row_modes(row):
    if row.get("global_extend") is True:
        return "global_extend_local_" + str(row.get("following_mode"))
    if row.get("global_extend") is False:
        return "global_no_extend"
    return "unresolved"


def aggregate(records):
    if not records:
        return {"covered_gaps": 0}
    # Categorize each gap using only the largest intersecting worker interval;
    # other observations remain available in the detailed longest-gap result.
    calls=[max(g["observations"],key=lambda r:r.get("following_worker_overlap_ms",0),default={}) for g in records]
    return {
        "covered_gaps":len(records),
        "count_by_largest_overlapping_following_worker":dict(Counter(row_modes(r) for r in calls)),
        "summary_seconds":sum(g["mixed_s"] for g in records),
        "median_wait_coverage_fraction":median(g["result_wait_union_ms"]/(1e3*g["mixed_s"]) for g in records),
        "median_largest_following_worker_overlap_ms":median(c.get("following_worker_overlap_ms",0) for c in calls),
        "copy_before_after":dict(Counter(f"{r.get('copy_before','unmeasured')}->{r.get('copy_after','unmeasured')}"
                                         for r in calls)),
    }


def projected_devices(job,gaps,origin):
    result=[]
    for file in sorted((job/"device-analysis").glob("*/mapped.json")):
        raw=file.read_bytes()
        body=json.loads(raw)
        capture=body["capture"]
        a,b=(capture[key]/1e9 for key in ("host_start_ns","host_end_ns"))
        overlaps=[{"client_gap_start_s":left-origin,"client_gap_mixed_s":right-start,
                   "overlap_ms":(min(b,right)-max(a,start))*1e3}
                  for left,right,start,_ in gaps if max(a,start)<min(b,right)]
        result.append({
            "mode":capture["mode"],"global_extend":capture["global_extend"],"rank":capture["rank"],
            "following_native_step":capture["following_native_step"],
            "mapping_sha256":sha256(raw).hexdigest(),"worker_elapsed_ms":(b-a)*1e3,
            "device_union_us":body["device_union_us"],
            "top_ops":body["operator_duration_sums_us"][:8],
            "mixed_gap_overlaps":sorted(overlaps,key=lambda row:row["overlap_ms"],reverse=True)[:3],
        })
    return result


def analyze(job, reference, clock, interval_tools, following_tools, formal_reader, timeline_reader):
    assert (job/"run.exit").read_text().strip()=="0"
    common=run_path(str(interval_tools))
    follow=run_path(str(following_tools))
    formal=run_path(str(formal_reader))["formal"]
    load_times=run_path(str(timeline_reader))["load_times"]
    stage,target,streams,receipt,target_pin=match_request(job,reference,formal,load_times)
    rid=target["target_request_id"]
    key=target["input_sha256"]
    origin=min(ts[0] for ts in streams.values())
    assert key in sorted(streams,key=lambda k:streams[k][0])[:16]
    assert follow["clocks_align"](clock,stage), "Client and scheduler clock proof did not match the run"
    gaps=common["mixed_gaps"](streams,key)
    assert gaps, "The target had no corresponding mixed output gap"
    long=[gap for gap in gaps if gap[1]-gap[2]>=JOINT_MIXED_GAP_CAP_S]
    largest=gaps[0]
    scope=round(largest[2]*1e9),round(largest[1]*1e9)
    results=[]
    for line in (job/"trace-inputs.sha256").read_text().splitlines():
        pin,location=line.split(maxsplit=1)
        path=Path(location).resolve(strict=True)
        path.relative_to(stage/"runtime/request-trace")
        if not path.name.startswith("scheduler-"):
            continue
        summary=common["summarize_trace"](path,pin,rid,streams[key],(largest[2],largest[1]),True)
        assert summary["full_host_capture"] and summary["clock_proof_and_http_bracket_passed"]
        rows=[json.loads(row) for row in path.read_bytes().splitlines() if row.strip()]
        longest=follow["following_overlaps"](rows,*scope,common["union_ns"])
        outcomes=[{"mixed_s":right-mixed,**follow["following_overlaps"](
            rows,round(mixed*1e9),round(right*1e9),common["union_ns"])}
            for _,right,mixed,_ in long]
        results.append({
            **summary,
            "longest_gap_following":longest,
            "aggregate_above_joint_budget_cap":aggregate(outcomes),
        })
    assert len(results)==4 and len({r["ranks"]["dp_rank"] for r in results})==1
    left,right,mixed,count=largest
    return {
        "scope":"Same-host diagnostic request, exact frozen inputs and client clock proof. Device activity covers only the bound samples; host event durations can overlap.",
        "target_request_id":rid,"input_sha256":key,"target_selection_sha256":target_pin,
        "clock_proof_sha256":sha256(clock.read_bytes()).hexdigest(),
        "trace_run_receipt_sha256":receipt,
        "historical_gap_ms":target["gap_total_seconds"]*1e3,
        "reproduced_longest_target_active_gap":{
            "client_elapsed_s":left-origin,"global_silence_ms":(right-left)*1e3,
            "mixed_silence_ms":(right-mixed)*1e3,"producing_clients":count},
        "qualifying_gaps_above_joint_budget_cap":len(long),
        "host_ranks":results,
        "available_device_records":projected_devices(job,gaps,origin),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("job","reference","clock","interval_tools","following_tools","formal_reader","timeline_reader"):
        parser.add_argument(name,type=Path)
    print(json.dumps(analyze(**vars(parser.parse_args())),indent=2))
