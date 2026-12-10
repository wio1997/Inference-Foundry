"""Compare formal client phase durations on the main 910C host across revisions."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from runpy import run_path


SGLANG = "fused_sglang"
LENGTHS = (32768, 65536, 131072, 262144)


def streaming_by_concurrency(windows):
    events = defaultdict(lambda: [0, 0])
    for start, first, end in windows:
        events[start][0] += 1
        events[first][0] -= 1
        events[first][1] += 1
        events[end][1] -= 1
    buckets = {f"{low}-{low + 3}": 0.0 for low in range(1, 17, 4)}
    last = min(events)
    waiting = active = 0
    for time, (wait_delta, active_delta) in sorted(events.items()):
        if not waiting and active:
            low = ((active - 1) // 4) * 4 + 1
            buckets[f"{low}-{low + 3}"] += time - last
        waiting += wait_delta
        active += active_delta
        assert waiting >= 0 and active >= 0 and waiting + active <= 16
        last = time
    assert waiting == active == 0
    return buckets


def read(path, expected, phases):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"The receipt differs from its pin: {path.name}")
    receipt = json.loads(raw)
    result = {}
    for row in receipt["phases"]:
        if row["phase"] != "formal":
            continue
        assert (row["valid_requests"], row["output_tokens_per_request"], row["peak_client_concurrency"]) == (32, 1024, 16)
        assert not row["steady_activity"]["observed_activity"]
        windows = [(t["start"], t["first_token"], t["end"]) for t in row["timestamps_s"]]
        assert len(windows) == 32 and all(0 <= a <= b <= c for a, b, c in windows)
        allocation = phases(dict(enumerate(windows)))
        assert isclose(sum(allocation.values()), row["client_duration_s"], abs_tol=0.001)
        streaming = streaming_by_concurrency(windows)
        assert isclose(sum(streaming.values()), allocation["streaming_only"], abs_tol=0.001)
        assert row["input_tokens"] not in result
        result[row["input_tokens"]] = allocation, streaming
    return result


def compare(matrix_path, release_path, old, new, fusion_sources, compare_script):
    phases = run_path(str(compare_script))["phases"]
    raw = matrix_path.read_bytes()
    matrix = json.loads(raw)
    release = json.loads(release_path.read_bytes())
    assert matrix["vllm_reference_version"]["compared_previous_receipt_sha256"] == release["vllm_032_receipt_sha256"]
    assert release["eight_raw_request_phases_verified"]
    vllm_reference, = matrix["provenance"]["vllm"]
    before = read(old, release["vllm_032_receipt_sha256"], phases)
    after = read(new, vllm_reference["sha256"], phases)
    paths = {path.name: path for path in fusion_sources}
    provenance = {entry["file"]: entry["sha256"] for entry in matrix["provenance"][SGLANG]}
    scores = {}
    for profile in matrix["profiles"]:
        name = profile["measured"][SGLANG]["formal_receipt_file"]
        if name not in scores:
            scores[name] = read(paths[name], provenance[name], phases)
    assert tuple(before) == tuple(after) == LENGTHS
    data = []
    for profile in matrix["profiles"]:
        length = profile["input_tokens"]
        (current, current_streams), (prior, prior_streams) = after[length], before[length]
        selected = profile["measured"][SGLANG]["formal_receipt_file"]
        fusion, fusion_streams = scores[selected][length]
        delta = {mode: current[mode] - prior[mode] for mode in current}
        above_vllm = {mode: max(0.0, fusion[mode] - current[mode]) for mode in fusion}
        data.append({
            "input_tokens": length,
            "vllm_032_seconds": prior, "vllm_034_seconds": current, "sglang_fusion_seconds": fusion,
            "vllm_034_minus_032_seconds": delta,
            "sglang_seconds_to_save_for_tps_target": profile["minimum_fusion_seconds_to_save"],
            "sglang_seconds_above_vllm034_per_phase": above_vllm,
            "pure_streaming_s_by_active_requests": {
                "vllm_032": prior_streams, "vllm_034": current_streams, "fused_sglang": fusion_streams,
            },
        })
    return {
        "scope": "同机正式窗口按客户端同时等首词、出流或两者并存划分。阶段内包含设备和主机的重叠活动。",
        "matrix_sha256": sha256(raw).hexdigest(),
        "profiles": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix_path", "release_path", "old", "new", "compare_script"):
        parser.add_argument(name, type=Path)
    parser.add_argument("fusion_sources", type=Path, nargs="+")
    print(json.dumps(compare(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
