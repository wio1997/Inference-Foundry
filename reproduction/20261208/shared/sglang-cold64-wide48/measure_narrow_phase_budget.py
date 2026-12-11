"""Quantify the remaining cold-64K targets on the actual same-host narrow control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean


NARROW_ACCEPTED = "848189de4a560626850e571ed06137fe8e3ccc6871ae647e4202f4c370278189"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def budget(stage,tools,replay):
    assert (stage/"formal.exit").read_text().strip()=="0"
    assert sha256((stage/"fixed-answer-65536.json").read_bytes()).hexdigest()==QUALITY
    analyzer=run_path(str(tools/"audit_cold64_prefill_overlap_pair.py"))
    receipt=analyzer["accepted"](stage)
    reader=run_path(str(tools/"audit_cann93_cold32_stream_tail.py"))["formal"]
    load=run_path(str(stage/"runtime/analyze_stream_timeline.py"))["load_times"]
    actual,pin=reader(receipt,load,65536)
    assert pin==NARROW_ACCEPTED and len(actual)==32
    math=run_path(str(replay))
    requests=[(a[0],a[1],a[-1]) for a in actual.values()]
    times=sorted({value for row in requests for value in row})
    phases=math["PHASES"]
    clock=math["phase_times"](requests,times)
    measured=math["replay"](requests,clock,dict.fromkeys(phases,1.0))
    expected=analyzer["latency"](receipt,measured["wall_s"])
    for metric,value in expected.items():
        assert abs(measured[metric]-value)<(.001 if metric=="output_tps" else .051),metric
    targets=analyzer["TARGETS"]
    requirements={}
    for scope in (("mixed",),("streaming_only",),("mixed","streaming_only")):
        def evaluate(removed):
            factors={p:1-removed if p in scope else 1.0 for p in phases}
            return math["replay"](requests,clock,factors)
        duration=sum(clock[times[-1]][p] for p in scope)
        needed={metric:math["minimum_reduction"](evaluate,targets,keys)
                for metric,keys in [(k,(k,)) for k in targets]+[("all",tuple(targets))]}
        requirements["+".join(scope)]={"observed_seconds":duration,
             "needed_removed_seconds":{metric:None if value is None else value*duration for metric,value in needed.items()}}
    ordered=sorted(actual,key=lambda key:actual[key][0])
    cohorts={}
    for name,keys in (("first_wave",ordered[:16]),("refill",ordered[16:])):
        cohort=[actual[k] for k in keys]
        cohorts[name]={"ttft_mean_ms":mean((r[1]-r[0])*1000 for r in cohort),
                       "tpot_mean_ms":mean((r[-1]-r[1])*1000/1023 for r in cohort)}
    return {"scope":"Fixed-order client timestamp sensitivity on the actual narrow-control receipt. "
                    "The uniform phase compression estimates are client-clock calculations.",
            "narrow_accepted_sha256":pin,"fixed_answers_sha256":QUALITY,
            "replay_source_sha256":sha256(replay.read_bytes()).hexdigest(),
            "narrow_observed_metrics":measured,"observed_phases_s":clock[times[-1]],
            "observed_cohorts":cohorts,"targets":targets,"phase_sensitivity":requirements}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stage","tools","replay"):
        p.add_argument(name,type=Path)
    print(json.dumps(budget(**vars(p.parse_args())),indent=2,allow_nan=False))
