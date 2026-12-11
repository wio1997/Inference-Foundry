"""Localize the cold-128K mixed-phase change within a verified same-host pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median


TIER = 131072
QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"


def measure(root, tools, phase_model):
    proof_bytes = (root / "cold128-comparison.json").read_bytes()
    proof = json.loads(proof_bytes)
    assert (root / "pair.exit").read_text().strip() == "0"
    assert (proof["paired_all_inputs"], proof["paired_first_wave_inputs"]) == (32, 16)
    assert proof["cold128_quality_sha256"] == QUALITY
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(root / "control/runtime/analyze_stream_timeline.py"))["load_times"]
    phase_times = run_path(str(phase_model))["phase_times"]
    per_role, records = {}, {}
    for role in ("control", "candidate"):
        decoded, pin = formal(accepted(root / role), timeline, TIER)
        assert pin == proof["accepted_sha256"][role]
        records[role] = decoded
        ordered = sorted(decoded, key=lambda item: decoded[item][0])
        req = [(row[0],row[1],row[-1]) for row in decoded.values()]
        endpoints = sorted({point for row in req for point in row})
        before, cut, latest = endpoints[0], decoded[ordered[16]][0], endpoints[-1]
        times = phase_times(req, endpoints)
        actual = proof["formal_metrics"][role]["client_phase_seconds"]
        assert all(abs(value - actual[key]) < .001 for key, value in times[latest].items())
        per_role[role] = {
            "first_refill_submit_s": cut-before,
            "initial_latest_first_token_s":max(decoded[k][1] for k in ordered[:16])-before,
            "before_refill_s":times[cut],
            "after_refill_s":{name:times[latest][name]-times[cut][name] for name in times[latest]},
            "latest_completion_cohort":"first_wave" if max(decoded, key=lambda k: decoded[k][-1]) in ordered[:16] else "refill",
        }
    left, right = records["control"], records["candidate"]
    queue = sorted(left, key=lambda item: left[item][0])
    assert set(queue[:16]) == set(sorted(right,key=lambda item:right[item][0])[:16])
    paired = {}
    for name, keys in (("first_wave",queue[:16]),("refill",queue[16:])):
        ttft = []
        tpot = []
        for key in keys:
            a,b = left[key],right[key]
            ttft.append((b[1]-b[0]-a[1]+a[0])*1000)
            tpot.append((b[-1]-b[1]-a[-1]+a[1])*1000/1023)
        paired[name] = {"ttft_mean_delta_ms":mean(ttft),"ttft_median_delta_ms":median(ttft),
                        "tpot_mean_delta_ms":mean(tpot),"tpot_median_delta_ms":median(tpot)}
    return {"scope":"Observed paired client clocks at one host, using actual first refill submission as the split.",
            "pair_sha256":sha256(proof_bytes).hexdigest(),"roles":per_role,"cohorts":paired,
            "mixed_delta_seconds":{key:per_role["candidate"][key]["mixed"]-per_role["control"][key]["mixed"]
                                   for key in ("before_refill_s","after_refill_s")}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","tools","phase_model"):
        p.add_argument(key,type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2,allow_nan=False))
