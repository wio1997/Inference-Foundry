"""Estimate timing reductions under fixed request order and observed phase spans."""

import argparse
from hashlib import sha256
from heapq import heapify, heappop, heappush
import json
from pathlib import Path

from summarize_main_host_acceptance import read_profiles


def replay(requests, concurrency, ttft_factor, postfirst_factor):
    offsets = [start + ttft * ttft_factor + postfirst * postfirst_factor
               for start, ttft, postfirst in requests[:concurrency]]
    heapify(offsets)
    for _, ttft, postfirst in requests[concurrency:]:
        ready = heappop(offsets)
        heappush(offsets, ready + ttft * ttft_factor + postfirst * postfirst_factor)
    return max(offsets)


def required_reduction(schedule, budget):
    if schedule(0) > budget:
        return None
    if schedule(1) <= budget:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(42):
        mid = (low + high) / 2
        if schedule(mid) <= budget:
            low = mid
        else:
            high = mid
    return 100 * (1 - low)


def analyze(matrix_path, receipt_paths):
    raw_matrix = matrix_path.read_bytes()
    matrix = json.loads(raw_matrix)
    paths = {path.name: path for path in receipt_paths}
    if len(paths) != len(receipt_paths):
        raise ValueError("Receipt filenames must be unique")
    expected = {item["file"]: item["sha256"] for role in matrix["provenance"].values() for item in role}
    checked = {}
    rows = []
    slots = matrix["concurrency"]
    for profile in matrix["profiles"]:
        length = profile["input_tokens"]
        measurements = profile["measured"]
        for role, target in (
            ("xllm", measurements["vllm"]["client_wall_s"]),
            ("deepinfer", measurements["vllm"]["client_wall_s"]),
            ("fused_sglang", profile["maximum_fusion_client_wall_s_at_target"]),
        ):
            measured = measurements[role]
            if measured["client_wall_s"] <= target:
                continue
            name = measured["formal_receipt_file"]
            engine = "sglang" if role == "fused_sglang" else role
            if name not in checked:
                file = paths[name]
                raw = file.read_bytes()
                if sha256(raw).hexdigest() != expected[name]:
                    raise ValueError(f"Unexpected checksum for {name}")
                read_profiles([file], engine)
                checked[name] = json.loads(raw)
            phase, = (row for row in checked[name]["phases"]
                      if row["phase"] == "formal" and row["input_tokens"] == length)
            queries = sorted(phase["timestamps_s"], key=lambda row: row["start"])
            earliest_start = queries[0]["start"]
            spans = [(row["start"] - earliest_start, row["first_token"] - row["start"],
                      row["end"] - row["first_token"]) for row in queries]
            original = replay(spans, slots, 1, 1)
            if abs(original - phase["client_duration_s"]) > 0.02:
                raise ValueError(f"{name} does not reproduce C16 refill within 20 ms at {length}")
            rows.append({
                "engine": role, "input_tokens": length, "receipt_sha256": expected[name],
                "measured_wall_s": phase["client_duration_s"], "target_wall_s": target,
                "replayed_wall_s": original,
                "wall_s_with_immediate_first_tokens": replay(spans, slots, 0, 1),
                "ttft_only_uniform_reduction_pct": required_reduction(lambda t: replay(spans, slots, t, 1), target),
                "postfirst_only_uniform_reduction_pct": required_reduction(lambda t: replay(spans, slots, 1, t), target),
            })
    return {
        "scope": "固定实测请求先后顺序和首批到达偏移，后续请求在 C16 容量释放时立即开始。各请求的首词等待和首词后区间分别按统一比例缩放，其他区间保留原实测长度。该模型用于筛选干预位置，实际调度和性能仍需设备验证。",
        "null_result": "即使将对应阶段的全体时长降为零，固定顺序和另一阶段用时的模型仍无法达到对应目标。",
        "matrix_sha256": sha256(raw_matrix).hexdigest(),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(analyze(args.matrix, args.receipts), ensure_ascii=False, indent=2))
