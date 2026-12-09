"""Recompute a cold 256K client comparison from the two local SQLite sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def formal(run, streams, load_times):
    root = run / "aisbench"
    raw = (root / "formal_262144_validated.json").read_bytes()
    d = json.loads(raw)
    q = d["request"]
    if (q["input_tokens"], q["successful"], q["output_tokens"], q["max_concurrency"]) != (262144, 32, 1024, 16):
        raise ValueError("Incorrect cold 256K request contract")
    if not q["exact_actual_inputs_match_shared_dataset"] or not d["steady_activity_passed"]:
        raise ValueError("Formal phase failed frozen data or steady-state checks")
    if d["compile_markers"] or d["changed_compile_artifacts"]:
        raise ValueError("Formal phase has compile activity")
    points = streams(root, q, load_times)
    if len(points) != 32:
        raise ValueError("Expected 32 frozen request identities")
    return d, points, sha256(raw).hexdigest()


def summarize(d, points, digest, measure):
    seconds = measure(points.values())
    wall = sum(seconds.values())
    t = d["timing"]
    if abs(wall - t["duration_s"]) > 0.001 or t["observed_peak_concurrency"] != 16:
        raise ValueError("SQLite wall clock or concurrency differs from the accepted formal window")
    return {
        "receipt_sha256": digest, "valid_requests":len(points), "elapsed_seconds":wall,
        "output_tps":32768/wall, "state_seconds":seconds,
        "observed_peak_concurrency":t["observed_peak_concurrency"],
        "observed_average_concurrency":t["observed_average_concurrency"],
        "latency_ms":{k:d["aisbench"][k] for k in ("ttft_mean_ms","ttft_p99_ms","tpot_mean_ms","tpot_p99_ms")},
        "compile_markers":0,"changed_compile_artifacts":0,
    }


def compare(control, candidate, reader, timeline, phases):
    read = run_path(str(reader))["read_streams"]
    load = run_path(str(timeline))["load_times"]
    measure = run_path(str(phases))["phase_seconds"]
    a, before, ah = formal(control, read, load)
    b, after, bh = formal(candidate, read, load)
    if before.keys() != after.keys():
        raise ValueError("The two phases do not have the same frozen input identities")
    stats_a, stats_b = summarize(a, before, ah, measure), summarize(b, after, bh, measure)
    order_a, order_b = (sorted(data, key=lambda key:data[key][0])[:16] for data in (before,after))
    first_a, first_b = min(x[0] for x in before.values()), min(x[0] for x in after.values())
    matched = {
        key:{"submit_delta_s":(after[key][0]-first_b)-(before[key][0]-first_a),
             "ttft_delta_s":(after[key][1]-after[key][0])-(before[key][1]-before[key][0]),
             "post_first_delta_s":(after[key][-1]-after[key][1])-(before[key][-1]-before[key][1])}
        for key in before
    }
    return {
        "scope":"Sequential cold 256K arms on the same 910C; four-slice candidate and existing burst-yield-off control. Formal request validity and client timing only.",
        "control":stats_a,"candidate":stats_b,
        "matched_inputs":len(matched),"matched_initial_wave":len(set(order_a)&set(order_b)),
        "median_paired_delta_s":{k:median(r[k] for r in matched.values()) for k in next(iter(matched.values()))},
        "candidate_minus_control_client_state_s":{k:stats_b["state_seconds"][k]-v for k,v in stats_a["state_seconds"].items()},
        "relative_tps_change":stats_b["output_tps"]/stats_a["output_tps"]-1,
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("control","candidate","reader","timeline","phases"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(**vars(args)),indent=2))
