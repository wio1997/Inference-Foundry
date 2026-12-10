"""Qualify the cold-32K replay-tail small-context comparison against the admitted control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


TARGETS = {'output_tps': 618.521008247063, 'ttft_mean_ms': 3452.3333333333335, 'ttft_p99_ms': 7966.533333333333, 'tpot_mean_ms': 18.2, 'tpot_p99_ms': 30.866666666666664}
CONTROL_SHA = "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c"
QUALITY_SHA = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"


def accepted(stage):
    path, = (stage/"runtime/results/sglang").glob("*/accepted_phases.json")
    return path


def latency(path, duration_s):
    document=json.loads(path.read_bytes())
    row,=(row for row in document["formal_metrics"] if row["input_tokens"]==32768)
    target_tps=32*1024/duration_s
    assert abs(duration_s-row["duration_s"]) < .001
    assert abs(target_tps-row["aggregate_output_tokens_per_s"]) < .001
    return {"output_tps":target_tps,**{k:row[k] for k in TARGETS if k!="output_tps"}}


def compare(job, reference, read_formal, load_times, phases):
    assert (job/"trial.exit").read_text().strip()=="0"
    stage=Path((job/"candidate.path").read_text().strip()).resolve(strict=True)
    for root in (reference,stage):
        assert sha256((root/"fixed-answer-32768.json").read_bytes()).hexdigest()==QUALITY_SHA
    before,after=map(accepted,(reference,stage))
    old,first=read_formal(before,load_times,32768)
    new,second=read_formal(after,load_times,32768)
    assert first==CONTROL_SHA and old.keys()==new.keys() and len(old)==32
    first_wave=set(sorted(old,key=lambda key:old[key][0])[:16])
    assert first_wave==set(sorted(new,key=lambda key:new[key][0])[:16])
    one,two=phases(old),phases(new)
    control,candidate=latency(before,sum(one.values())),latency(after,sum(two.values()))
    scope=json.loads((job/"formal-tail-small-context.json").read_bytes())
    assert scope["accepted_phases_sha256"]==second and scope["fixed_answer_sha256"]==QUALITY_SHA
    assert set(map(int,scope["formal_marker_counts_by_rank"]))==set(range(16))
    passed={name:(candidate[name]>=TARGETS[name] if name=="output_tps" else candidate[name]<=TARGETS[name])
            for name in TARGETS}
    return {
        "scope":"One same-host frozen 32K formal pair with fixed-answer guard and sampled activation on all TP ranks. Client phase time is not a device interval.",
        "control_accepted_sha256":first,"candidate_accepted_sha256":second,
        "quality_sha256":QUALITY_SHA,
        "candidate_activation_sha256":sha256((job/"formal-tail-small-context.json").read_bytes()).hexdigest(),
        "eligible_ranks":len(scope["formal_marker_counts_by_rank"]),
        "native_cc_buffer_sizes_bytes_by_rank":scope["native_cc_buffer_sizes_bytes_by_rank"],
        "metrics":{"control":control,"candidate":candidate,"thresholds":TARGETS,"candidate_pass":passed},
        "client_phase_s":{"control":one,"candidate":two,"difference":{k:two[k]-one[k] for k in one}},
        "wall_delta_s":sum(two.values())-sum(one.values()),
        "median_first_wave_ttft_delta_s":median((new[k][1]-new[k][0])-(old[k][1]-old[k][0]) for k in sorted(first_wave)),
        "median_postfirst_delta_s":median((new[k][-1]-new[k][1])-(old[k][-1]-old[k][1]) for k in sorted(old)),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("job","reference","formal_reader","timeline_reader","phase_reader"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.job,args.reference,run_path(str(args.formal_reader))["formal"],
        run_path(str(args.timeline_reader))["load_times"],run_path(str(args.phase_reader))["phases"]),indent=2))
