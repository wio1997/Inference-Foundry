"""Bind fused dispatch rows and sampled counters to the two cold-64K profiles."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from map_member_profile import CSV_FIELDS, event_args, link_activities, load_trace, time_us


COUNTERS = (
    "aicore_time(us)", "aiv_time(us)", "aic_mac_time(us)", "aic_mte2_time(us)",
    "aiv_vec_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)", "cube_utilization(%)",
)


def summarize(z):
    n=len(z)
    return {"observations":n,"median":median(z),"minimum":min(z),"maximum":max(z)} if n else {
        "observations":0}


def audit(receipt_path, profile, kernels):
    receipt=json.loads(receipt_path.read_bytes())
    data_pin,events=load_trace(profile)
    assert data_pin==receipt["trace_sha256"]
    assert sha256(kernels.read_bytes()).hexdigest()==receipt["kernel_csv_sha256"]
    marker=events[receipt["marker_event"]]
    assert marker["name"]==receipt["capture"]["marker"]
    with kernels.open(encoding="utf-8-sig",newline="") as source:
        table=csv.DictReader(source)
        assert CSV_FIELDS <= set(table.fieldnames or ())
        raw=dict(enumerate(table,2))
    _,matched=link_activities(events,marker,raw.items(),str(receipt["verified_device_id"]))
    assert len(matched)==receipt["activity_count"]["verified_against_kernel_csv"]
    ordered=sorted(matched,key=lambda i:time_us(events[i],"ts"))
    dispatch=[i for i in ordered if events[i]["name"]=="DispatchFFNCombine"]
    owner=[]
    for i in ordered:
        ev=events[i]
        meta=event_args(ev)
        if ev["name"].startswith("hcom_allReduce") and all(
            str(meta.get(key))==val for key,val in (("rank_size","16"),("data_type","INT32"),("count","17"))
        ):
            owner.append(i)
    assert len(dispatch)==40 and len(owner)==20
    origin=time_us(events[ordered[0]],"ts")
    records=[]
    counters=defaultdict(list)
    counters_by_rows=defaultdict(lambda:defaultdict(list))
    shapes=Counter()
    layout=[]
    for index in ordered:
        event=events[index]
        if index in owner:
            layout.append("owner_sum")
        if index not in dispatch:
            continue
        layout.append("dispatch")
        correspondence=matched[index]
        assert events[correspondence[0]]["name"]=="aclnnDispatchFFNCombine"
        row=raw[correspondence[-1]]
        shape=row["Input Shapes"].strip('"').split(";")
        result=row["Output Shapes"].strip('"').split(";")
        assert len(shape)==8 and len(result)==2
        src_rows, src_channels=(map(int,shape[0].split(",")) if shape[0] else (0,None))
        key=(src_rows,shape[1],shape[2],shape[3],row["Block Num"],row["Mix Block Num"])
        shapes[key]+=1
        for name in COUNTERS:
            value=row[name].strip()
            if value not in ("","N/A","-","None"):
                counters[name].append(float(value))
                counters_by_rows[src_rows][name].append(float(value))
        records.append({
            "interval_start_ms":float((time_us(event,"ts")-origin)/1000),
            "duration_ms":float(time_us(event,"dur")/1000),
            "raw_csv_wait_ms":float(row["Wait Time(us)"])/1000,
            "input_rows":src_rows,"input_channels":src_channels,
            "input_geometry":shape,"output_geometry":result,
            "block_num":int(row["Block Num"]),"mix_block_num":int(row["Mix Block Num"]),
            "kernel_csv_line":correspondence[-1],
            "cube_utilization_pct":float(row["cube_utilization(%)"]) if row["cube_utilization(%)"].strip() else None,
        })
    decomposition=defaultdict(list)
    for item in records:
        decomposition[item["input_rows"]].append(item["duration_ms"])
    following_counts=[]
    for i,item in enumerate(layout):
        if item!="owner_sum":
            continue
        j=i+1
        while j<len(layout) and layout[j]!="owner_sum":
            j+=1
        following_counts.append(j-i-1)
    return {
        "scope":"One capture on one rank. Device counters report that sample, not model-layer ownership or a cross-rank critical path. Input rows refer to the sender's tensor, not work received from peers.",
        "capture":receipt["capture"],"mapping_receipt_sha256":sha256(receipt_path.read_bytes()).hexdigest(),
        "trace_sha256":data_pin,"kernel_details_sha256":receipt["kernel_csv_sha256"],
        "dispatch_calls":len(records),"owner_reduce_calls":len(owner),
        "dispatches_before_first_owner_reduce":layout.index("owner_sum"),
        "dispatch_count_after_each_owner_reduce":dict(Counter(following_counts)),
        "mode_device_duration_ms":summarize([record["duration_ms"] for record in records]),
        "duration_by_local_input_rows_ms":{str(k):summarize(v) for k,v in sorted(decomposition.items())},
        "sampled_kernel_counters":{k:summarize(counters[k]) for k in COUNTERS},
        "sampled_counters_by_local_rows":{
            str(rows): {k:summarize(counts[k]) for k in COUNTERS}
            for rows,counts in sorted(counters_by_rows.items())
        },
        "observed_geometry_counts":[{"sender_rows":key[0],"w13":key[1],"w2":key[2],"ids":key[3],
                                     "block":int(key[4]),"mixed_blocks":int(key[5]),"count":count}
                                    for key,count in sorted(shapes.items())],
        "dispatch_records":records,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("receipt_path","profile","kernels"):
        cli.add_argument(name,type=Path)
    print(json.dumps(audit(**vars(cli.parse_args())),indent=2))
