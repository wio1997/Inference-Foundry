"""Show where the cold-64K Q/KV overlap changed the same requests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median, quantiles


def summarize(rows):
    if not rows:
        return {"requests": 0}
    output = {"requests": len(rows)}
    for key in ("ttft_ms","client_tpot_ms","frames"):
        vals = [row[key] for row in rows]
        output[key] = {"mean": mean(vals), "median": median(vals), "minimum": min(vals), "maximum": max(vals)}
        if len(vals) > 1:
            output[key]["p99"] = quantiles(vals,n=100,method="inclusive")[98]
    return output


def progress(times):
    first, token = times[:2]
    return {
        "ttft_ms": (token - first) * 1000,
        "client_tpot_ms": (times[-1] - token) * 1000 / 1023,
        "frames": len(times) - 1,
    }


def read(p, formal, loader):
    predictions = {}
    timings, digest = formal(p,loader,65536,predictions)
    assert len(timings) == 32 and predictions.keys() == timings.keys()
    assert all(isinstance(output,str) and output for output in predictions.values())
    return timings, predictions, digest


def compare(base, candidate, paired, formal, loader):
    paired_raw=paired.read_bytes()
    proof=json.loads(paired_raw)
    control,c_text,c_pin = read(base,formal,loader)
    trial,t_text,t_pin = read(candidate,formal,loader)
    assert (c_pin,t_pin) == (proof["control_accepted_sha256"],proof["candidate_accepted_sha256"])
    assert control.keys() == trial.keys()
    initial=set(sorted(control,key=lambda k:control[k][0])[:16])
    assert initial == set(sorted(trial,key=lambda k:trial[k][0])[:16])
    groups={"first_wave":[], "refill":[], "matched_response":[], "different_response":[]}
    outliers=[]
    for key in sorted(control):
        before,after = progress(control[key]),progress(trial[key])
        equal = c_text[key] == t_text[key]
        entry = {
            "input_sha256":key,"control":before,"candidate":after,
            "delta":{metric:after[metric]-before[metric] for metric in before},
            "equal_response_text":equal,
        }
        group="first_wave" if key in initial else "refill"
        groups[group].append(entry)
        groups["matched_response" if equal else "different_response"].append(entry)
        outliers.append({**entry,"client_cohort":group})

    details={}
    for key, rows in groups.items():
        details[key] = {
            arm:summarize([row[arm] for row in rows])
            for arm in ("control","candidate","delta")
        }
        details[key]["response_equality"] = dict(Counter(
            "same" if row["equal_response_text"] else "different" for row in rows))
    for key, summary in proof["metrics"].items():
        if key not in ("control","candidate"):
            continue
        recalculated=summarize([r[key] for r in outliers])
        # The independent timestamps cover the observed client endpoints.
        # Retain the mismatch if an aggregate definition differs.
        details.setdefault("aggregate_minus_time_points",{})[key] = {
            metric: summary[metric] - recalculated[field][stat]
            for metric,field,stat in (
                ("ttft_mean_ms","ttft_ms","mean"),("ttft_p99_ms","ttft_ms","p99"),
                ("tpot_mean_ms","client_tpot_ms","mean"),("tpot_p99_ms","client_tpot_ms","p99"),
            )
        }
    return {
        "scope":"Exact frozen-input pairs in one same-host benchmark. Response equality uses the observed free-generation strings; the scored fixed-answer guard is separate. Client frames can contain several tokens.",
        "paired_formal_sha256":sha256(paired_raw).hexdigest(),
        "cohorts":details,
        "top_new_ttft":[r for r in sorted(outliers,key=lambda k:k["candidate"]["ttft_ms"],reverse=True)[:4]],
        "top_prior_ttft":[r for r in sorted(outliers,key=lambda k:k["control"]["ttft_ms"],reverse=True)[:4]],
        "top_new_client_tpot":[r for r in sorted(outliers,key=lambda k:k["candidate"]["client_tpot_ms"],reverse=True)[:4]],
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("baseline","candidate","paired","formal_reader","timeline_reader"):
        parser.add_argument(n,type=Path)
    a=parser.parse_args()
    print(json.dumps(compare(a.baseline,a.candidate,a.paired,run_path(str(a.formal_reader))["formal"],
                             run_path(str(a.timeline_reader))["load_times"]),indent=2))
