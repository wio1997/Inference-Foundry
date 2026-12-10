"""Replay the five joint metrics after capping observed mixed client silence."""

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import mean, quantiles


ACCEPTED = {
    32768: "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c",
    65536: "1c0b94fea90850c2881669a1b9c16b5d171eba4333182b6bbb90fcd1950598cb",
}
TARGET_METRICS = ("output_tps", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def mixed_gaps(requests):
    frames = sorted({t for row in requests for t in row[1:]})
    gaps = []
    for first, last in zip(frames, frames[1:]):
        if not any(row[1] <= first < row[-1] for row in requests):
            continue
        arrivals = [row[0] for row in requests if first < row[0] < last]
        waiting = any(row[0] <= first < row[1] for row in requests)
        mixed_start = first if waiting else min(arrivals, default=last)
        if mixed_start < last:
            gaps.append((first, last, mixed_start))
    return gaps


def transform(gaps, cap):
    starts, ends, totals = [], [], [0.0]
    for gap_start, end, mixed_start in gaps:
        start = max(gap_start + cap, mixed_start)
        if start < end:
            starts.append(start)
            ends.append(end)
            totals.append(totals[-1] + end - start)

    def timestamp(value):
        n = bisect_right(starts, value)
        if n:
            return value - totals[n-1] - min(value, ends[n-1]) + starts[n-1]
        return value

    return timestamp, totals[-1], len(starts)


def calculate(requests, gaps, cap):
    map_time, reduction, changed = transform(gaps, cap)
    rows = [(map_time(r[0]), map_time(r[1]), map_time(r[-1])) for r in requests]
    ttft = [(first - start) * 1e3 for start, first, _ in rows]
    tpot = [(end - first) * 1e3 / 1023 for _, first, end in rows]
    # This is a time-axis replay with fixed output lengths, hence one
    # uniform monotone transform per phase and no new admission assumptions.
    wall = max(r[-1] for r in rows) - min(r[0] for r in rows)
    return {"wall_s":wall, "output_tps":len(rows)*1024/wall,
            "ttft_mean_ms":mean(ttft), "ttft_p99_ms":quantiles(ttft,n=100,method="inclusive")[98],
            "tpot_mean_ms":mean(tpot), "tpot_p99_ms":quantiles(tpot,n=100,method="inclusive")[98],
            "removed_mixed_seconds":reduction, "modified_global_gaps":changed}


def find_cap(check, largest):
    if not check(0.0):
        return None
    if check(largest):
        return largest
    low, high = 0.0, largest
    for _ in range(46):
        mid = (low + high) / 2.0
        if check(mid):
            low = mid
        else:
            high = mid
    return low


def audit(path, length, reference, formal, load_times):
    raw, digest = formal(path, load_times, length)
    assert digest == ACCEPTED[length]
    start = min(row[0] for row in raw.values())
    requests = [tuple(t - start for t in row) for row in raw.values()]
    assert len(requests) == 32
    gaps = mixed_gaps(requests)
    largest = max(right-left for left,right,_ in gaps)
    observed = calculate(requests, gaps, largest)
    target = {key:reference[key]["fusion_target"] for key in TARGET_METRICS}
    residual = {key:observed[key]-reference[key]["fusion_measured"] for key in TARGET_METRICS}
    assert abs(residual["output_tps"]) < .001
    # AISBench publishes latency rounded to 0.1 ms.
    assert all(abs(residual[key]) < .051 for key in TARGET_METRICS[1:]), residual

    def evaluate(cap):
        row = calculate(requests, gaps, cap)
        return {**row, "passed":{key:(row[key] >= target[key] if key=="output_tps" else row[key] <= target[key])
                                 for key in TARGET_METRICS}}

    limits = {
        "output_tps":find_cap(lambda cap:evaluate(cap)["passed"]["output_tps"],largest),
        "all_five_metrics":find_cap(lambda cap:all(evaluate(cap)["passed"].values()),largest),
    }

    def scenario(cap):
        return None if cap is None else {"cap_s":cap, **evaluate(cap)}

    return {
        "input_tokens":length, "accepted_phases_sha256":digest, "targets":target,
        "original":scenario(largest), "at_250ms":scenario(.25),
        "largest_cap_meeting_tps":scenario(limits["output_tps"]),
        "largest_cap_meeting_all_five":scenario(limits["all_five_metrics"]),
        "all_mixed_gaps_deleted":scenario(0),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("cold32","cold64","joint_targets","formal_reader","timeline_reader"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    raw=args.joint_targets.read_bytes()
    matrix={row["input_tokens"]:row["metrics"] for row in json.loads(raw)["profiles"]}
    formal=run_path(str(args.formal_reader))["formal"]
    load_times=run_path(str(args.timeline_reader))["load_times"]
    print(json.dumps({
        "scope":"Optimistic fixed-order client time-axis compression. Remove only the mixed tail of merged no-frame intervals. Holding the other intervals unchanged neither predicts device speed nor assumes that this silence is removable.",
        "joint_targets_sha256":sha256(raw).hexdigest(),
        "profiles":[audit(path,n,matrix[n],formal,load_times)
                    for n,path in ((32768,args.cold32),(65536,args.cold64))],
    },indent=2))


if __name__ == "__main__":
    main()
