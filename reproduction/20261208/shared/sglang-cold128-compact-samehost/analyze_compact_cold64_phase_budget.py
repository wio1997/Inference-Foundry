"""Reapply the existing client-phase model to the qualified compact cold-64K pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median


def run(pair, base, candidate, tools, math_path):
    comparison = json.loads(pair.read_bytes())
    assert comparison["matched_frozen_requests"] == 32 and comparison["matched_first_wave_inputs"] == 16
    accept_tools = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(base / "runtime/analyze_stream_timeline.py"))["load_times"]
    math = run_path(str(math_path))
    targets = accept_tools["TARGETS"]
    names = ("shadow_gated_resident", "local_query_and_compact_return")
    streams = {}
    for label, stage in zip(names, (base, candidate)):
        assert (stage / "formal.exit").read_text().strip() == "0"
        streams[label], actual = formal(accept_tools["accepted"](stage), timeline, 65536)
        assert actual == comparison["accepted_sha256"][label]
    old, new = (streams[name] for name in names)
    assert old.keys() == new.keys()
    queue = sorted(new, key=lambda key: new[key][0])
    assert set(queue[:16]) == set(sorted(old, key=lambda key: old[key][0])[:16])
    cohorts = {}
    for stage, ids in (("first_wave", queue[:16]), ("refill", queue[16:])):
        pairs = [(old[key], new[key]) for key in ids]
        ttft = [(y[1] - y[0] - x[1] + x[0]) * 1000 for x, y in pairs]
        tpot = [(y[-1] - y[1] - x[-1] + x[1]) * 1000 / 1023 for x, y in pairs]
        cohorts[stage] = {"ttft_paired_mean_ms": mean(ttft), "ttft_paired_median_ms": median(ttft),
                          "tpot_paired_mean_ms": mean(tpot), "tpot_paired_median_ms": median(tpot)}
    rows = [(row[0], row[1], row[-1]) for row in new.values()]
    points = sorted({stamp for row in rows for stamp in row})
    phases = math["PHASES"]
    elapsed = math["phase_times"](rows, points)
    reference = math["replay"](rows, elapsed, dict.fromkeys(phases, 1.0))
    expected = comparison["metrics"][names[1]]
    for metric, value in expected.items():
        assert abs(reference[metric] - value) < (.001 if metric == "output_tps" else .051)
    scores = {}
    for phase in ("waiting_only", "mixed", "streaming_only"):
        def evaluate(reduction):
            retained = {name: 1 - reduction if name == phase else 1.0 for name in phases}
            return math["replay"](rows, elapsed, retained)
        removed = math["minimum_reduction"](evaluate, targets, tuple(targets))
        by_metric = {key: math["minimum_reduction"](evaluate, targets, (key,)) for key in targets}
        duration = elapsed[points[-1]][phase]
        scores[phase] = {"observed_seconds":duration,
                         "for_all_five_required_seconds":None if removed is None else removed * duration,
                         "required_seconds_by_metric":{key:None if f is None else f * duration for key, f in by_metric.items()}}
    return {"scope":"Paired client timestamps and optimistic uniform phase shortening. "
                    "The estimated reductions do not identify equally removable engine or device time.",
            "measurement_sha256":sha256(pair.read_bytes()).hexdigest(),
            "model_source_sha256":sha256(math_path.read_bytes()).hexdigest(),
            "cohort_deltas_candidate_minus_control":cohorts,
            "capabilities":scores,"candidate_observed":reference,"formal_matrix_thresholds":targets}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pair","base","candidate","tools","math_path"):
        p.add_argument(key,type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
