"""Audit TTFT targets by the first 16 submissions and their C16 refills."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


LENGTHS = (32768, 65536, 131072, 262144)


def percentile_99(values):
    ordered = sorted(values)
    slot = (len(ordered) - 1) * 0.99
    left = int(slot)
    return ordered[left] + (slot - left) * (ordered[left + 1] - ordered[left])


def cohort(values):
    return {"mean_ms": mean(values), "median_ms": median(values), "max_ms": max(values)}


def examine(receipt_path, expected, input_tokens, metrics):
    raw = receipt_path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Receipt SHA-256 differs from the main matrix: {receipt_path.name}")
    receipt = json.loads(raw)
    phase, = (entry for entry in receipt["phases"]
              if entry["input_tokens"] == input_tokens and entry["phase"] == "formal")
    assert (phase["valid_requests"], phase["peak_client_concurrency"], phase["output_tokens_per_request"]) == (32, 16, 1024)
    assert not phase["steady_activity"]["observed_activity"]
    times = sorted(phase["timestamps_s"], key=lambda row: row["start"])
    assert len(times) == 32 and all(0 <= t["start"] <= t["first_token"] <= t["end"] for t in times)
    assert times[15]["start"] < times[16]["start"]
    observed = [1000 * (row["first_token"] - row["start"]) for row in times]
    original_mean, original_p99 = mean(observed), percentile_99(observed)
    assert isclose(original_mean, metrics["ttft_mean_ms"], rel_tol=0, abs_tol=0.11)
    assert isclose(original_p99, metrics["ttft_p99_ms"], rel_tol=0, abs_tol=0.11)
    first, refill = observed[:16], observed[16:]
    top_two = sorted(range(32), key=lambda i: observed[i], reverse=True)[:2]
    return {
        "receipt_sha256": expected,
        "original_mean_ms": original_mean,
        "original_p99_ms": original_p99,
        "first_16_submissions": cohort(first),
        "last_16_submissions": cohort(refill),
        "two_largest_ttfts": [{"cohort": "first_16" if i < 16 else "last_16", "ttft_ms": observed[i]}
                              for i in top_two],
        "full_batch_p99_with_refill_ttft_zero_ms": percentile_99(first + [0.0] * 16),
        "full_batch_p99_with_first_wave_ttft_zero_ms": percentile_99(refill + [0.0] * 16),
    }


def audit(matrix_path, targets_path, receipt_paths):
    raw = matrix_path.read_bytes()
    matrix = json.loads(raw)
    digest = sha256(raw).hexdigest()
    targets = json.loads(targets_path.read_bytes())
    assert targets["source_matrix_sha256"] == digest
    assert tuple(p["input_tokens"] for p in matrix["profiles"]) == LENGTHS
    assert tuple(p["input_tokens"] for p in targets["profiles"]) == LENGTHS
    files = {}
    for path in receipt_paths:
        files.setdefault(path.name, []).append(path)
    pins = {role: {r["file"]: r["sha256"] for r in sources}
            for role, sources in matrix["provenance"].items()}
    profiles = []
    for row, goal in zip(matrix["profiles"], targets["profiles"]):
        observations = {}
        for role, measurement in row["measured"].items():
            name = measurement["formal_receipt_file"]
            expected = pins[role][name]
            same = next((f for f in files.get(name, ()) if sha256(f.read_bytes()).hexdigest() == expected), None)
            if same is None:
                raise ValueError(f"Missing validated receipt {name}")
            observations[role] = examine(same, expected, row["input_tokens"], measurement["latency_ms"])
        target = goal["metrics"]["ttft_p99_ms"]["fusion_target"]
        fusion = observations["fused_sglang"]
        profiles.append({
            "input_tokens": row["input_tokens"],
            "target_mean_ms": goal["metrics"]["ttft_mean_ms"]["fusion_target"],
            "target_p99_ms": target,
            "refill_only_change_can_reach_p99_under_zero_bound":
                fusion["full_batch_p99_with_refill_ttft_zero_ms"] <= target,
            "first_wave_only_change_can_reach_p99_under_zero_bound":
                fusion["full_batch_p99_with_first_wave_ttft_zero_ms"] <= target,
            "observations": observations,
        })
    return {
        "scope": "按每次同机计分的客户端提交顺序划分两批。清零一批只是另一批保持已测延迟时的乐观下界。",
        "matrix_sha256": digest,
        "joint_targets_sha256": sha256(targets_path.read_bytes()).hexdigest(),
        "profiles": profiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_path", type=Path)
    parser.add_argument("targets_path", type=Path)
    parser.add_argument("receipt_paths", type=Path, nargs="+")
    print(json.dumps(audit(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
