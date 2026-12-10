"""Compare received frame timing for matched cold 128K requests during pure streaming."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from runpy import run_path
from statistics import median, quantiles


def metrics(streams):
    events = defaultdict(lambda: [0, 0])
    for times in streams.values():
        assert len(times) > 2 and all(a <= b for a, b in zip(times, times[1:]))
        events[times[0]][0] += 1
        events[times[1]][0] -= 1
        events[times[1]][1] += 1
        events[times[-1]][1] -= 1
    times = sorted(events)
    cohorts = []
    waiting = active = 0
    for time in times:
        a, b = events[time]
        waiting += a
        active += b
        assert 0 <= waiting + active <= 16
        cohorts.append((waiting, active))
    assert waiting == active == 0

    gaps = defaultdict(list)
    skipped = 0
    all_gaps = []
    for points in streams.values():
        for start, end in zip(points[1:], points[2:]):
            elapsed_ms = 1000 * (end - start)
            all_gaps.append(elapsed_ms)
            index = bisect_right(times, start) - 1
            if index + 1 == len(times) or end > times[index + 1]:
                skipped += 1
                continue
            waiting, active = cohorts[index]
            if waiting or active <= 0:
                continue
            low = ((active - 1) // 4) * 4 + 1
            gaps[f"{low}-{low + 3}"].append(elapsed_ms)
    by_cohort = {}
    for name, values in sorted(gaps.items(), key=lambda item: int(item[0].split("-")[0])):
        cuts = quantiles(values, n=100, method="inclusive")
        by_cohort[name] = {"received_frame_intervals": len(values), "median_ms": median(values),
                           "p95_ms": cuts[94], "p99_ms": cuts[98]}
    return {
        "all_received_intervals": len(all_gaps),
        "intervals_crossing_cohort_boundary": skipped,
        "median_request_mean_output_tokens_per_received_interval": median(
            1023 / (len(points) - 2) for points in streams.values()
        ),
        "pure_streaming_intervals_by_active_requests": by_cohort,
    }


def compare(sglang, vllm, timeline, stream_tools, expected_sglang, expected_vllm):
    formal = run_path(str(stream_tools))["formal"]
    load = run_path(str(timeline))["load_times"]
    fusion, fusion_hash = formal(sglang, load, 131072)
    reference, vllm_hash = formal(vllm, load, 131072)
    assert (fusion_hash, vllm_hash) == (expected_sglang, expected_vllm)
    assert fusion.keys() == reference.keys() and len(fusion) == 32
    return {
        "scope": "同机 128K、32 条匹配冻结请求。出帧间隔只纳入全部位于单个纯流式并发区间的样本。",
        "source_sha256": {"fused_sglang": fusion_hash, "vllm_034": vllm_hash},
        "matched_requests": len(fusion),
        "fused_sglang": metrics(fusion), "vllm_034": metrics(reference),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sglang", "vllm", "timeline", "stream_tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("expected_sglang")
    parser.add_argument("expected_vllm")
    print(json.dumps(compare(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
