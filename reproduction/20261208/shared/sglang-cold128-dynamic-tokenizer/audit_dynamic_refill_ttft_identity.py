"""Attribute the cold-128K TTFT change to the same frozen requests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median


def analyze(baseline, candidate, paired, read_formal, timeline):
    descriptor = json.loads(paired.read_bytes())
    read = run_path(str(read_formal))["formal"]
    load_times = run_path(str(timeline))["load_times"]
    a, ah = read(baseline, load_times, 131072)
    b, bh = read(candidate, load_times, 131072)
    assert ah == descriptor["baseline"]["accepted_phases_sha256"]
    assert bh == descriptor["dynamic_batch_tokenizer"]["accepted_phases_sha256"]
    assert a.keys() == b.keys() and len(a) == 32
    initial_a = set(sorted(a, key=lambda k: a[k][0])[:16])
    initial_b = set(sorted(b, key=lambda k: b[k][0])[:16])
    if initial_a != initial_b:
        raise ValueError("The first submitted requests differ across arms")
    refill = set(a) - initial_a
    def duration(run, key):
        return run[key][1] - run[key][0]

    def changes(keys):
        values = [duration(b, key) - duration(a, key) for key in keys]
        return {"cases": len(values), "mean_delta_ttft_s": mean(values), "median_delta_ttft_s": median(values),
                "worst_delta_ttft_s": max(values)}

    late = max(sorted(refill), key=lambda key: duration(b, key))
    original_origin, new_origin = (min(row[0] for row in threads.values()) for threads in (a, b))
    def overview(values, origin):
        row = values[late]
        return {"submit_from_run_s": row[0] - origin, "first_token_from_run_s": row[1] - origin,
                "ttft_s": row[1] - row[0], "finish_from_run_s": row[-1] - origin,
                "frames_after_first_token": len(row) - 2}

    return {
        "scope": "同机冷128K计分原件，按冻结请求摘要配对。时刻以各次客户端时钟归零，尚无逐请求后端RID匹配。",
        "formal_pair_sha256": sha256(paired.read_bytes()).hexdigest(),
        "baseline_accepted_phases_sha256": ah, "dynamic_accepted_phases_sha256": bh,
        "first_wave": changes(initial_a), "refill": changes(refill),
        "slowest_dynamic_refill": {"request_sha256": late, "baseline": overview(a, original_origin),
                                   "dynamic_batch_tokenizer": overview(b, new_origin)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "paired", "read_formal", "timeline"):
        parser.add_argument(key, type=Path)
    print(json.dumps(analyze(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
