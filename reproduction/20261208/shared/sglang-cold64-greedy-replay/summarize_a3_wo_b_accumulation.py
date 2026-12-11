"""Bind per-rank Ascend WoB results to complete TP4 groups and compare arms."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


METHODS = ("aiv_bf16", "aiv_fp32", "aicpu_bf16")
TARGET_WEIGHT = "layers.20.attn.wo_b.weight"


def summarize(output, profiles_to_read):
    profiles_to_read = tuple(map(str, profiles_to_read))
    assert (output.parent / "run.exit").read_text().strip() == "0"
    sources, records = {}, []
    for rank in range(16):
        path = output / f"rank-{rank:02}.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["rank"] == rank and set(data["rows"]) == set(profiles_to_read)
        sources[path.name] = sha256(raw).hexdigest()
        records.append(data)
    weight = [record["weight_sha256"] for record in records]
    assert len(set(weight[:4])) == 4 and weight == weight[:4] * 4
    weight_name, = {record.get("weight", TARGET_WEIGHT) for record in records}
    profiles = {}
    for rows in profiles_to_read:
        assert all(set(record["rows"][rows]) == set(METHODS) for record in records)
        arms = {}
        for method in METHODS:
            samples = [record["rows"][rows][method] for record in records]
            assert all([r["input"] for r in sample] == [0, 1] for sample in samples)
            flat = [record for sample in samples for record in sample]
            assert all(r["comparison_repeats"] == 8 and r["graph_ms"] > 0 for r in flat)
            timing_windows, same_group_outputs = [], 0
            for start in range(0, 16, 4):
                for case in (0, 1):
                    group = [samples[rank][case] for rank in range(start, start + 4)]
                    timing_windows.append(max(r["graph_ms"] for r in group))
                    same_group_outputs += int(len({r["graph_sha256"] for r in group}) == 1)
            arms[method] = {
                "rank_cases": len(flat),
                "tp4_windows_identical_across_ranks": same_group_outputs,
                "tp4_windows": len(timing_windows),
                "median_slowest_rank_graph_ms": median(timing_windows),
                "sum_eager_repeat_changes": sum(r["eager_repeat_changes"] for r in flat),
                "sum_graph_repeat_changes": sum(r["graph_repeat_changes"] for r in flat),
                "max_eager_abs_vs_fp64_sum": max(r["eager_vs_fp64_sum"]["max_abs_error"] for r in flat),
                "max_graph_abs_vs_fp64_sum": max(r["graph_vs_fp64_sum"]["max_abs_error"] for r in flat),
                "rank_cases_graph_exact_vs_fp64_sum": sum(
                    r["graph_vs_fp64_sum"]["different_values"] == 0 for r in flat
                ),
                "rank_cases_graph_exact_vs_eager": sum(r["graph_vs_eager"]["different_values"] == 0 for r in flat),
            }
        profiles[rows] = {
            "arm": arms,
            "rank_cases_fp32_graph_equals_aicpu_bf16_graph": sum(
                r["rows"][rows]["aiv_fp32"][case]["graph_sha256"]
                == r["rows"][rows]["aicpu_bf16"][case]["graph_sha256"]
                for r in records for case in (0, 1)
            ),
        }
    return {
        "scope": "TP4 WoB with real BF16 weights and fixed synthetic activations, outside formal scoring",
        "weight": weight_name,
        "profiles": profiles,
        "weight_sha256_by_tp_rank": weight[:4],
        "per_rank_receipt_sha256": sources,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=(20, 128))
    args = parser.parse_args()
    if len(set(args.rows)) != len(args.rows):
        parser.error("--rows must be unique")
    print(json.dumps(summarize(args.output, args.rows), indent=2, allow_nan=False))
