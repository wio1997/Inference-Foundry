"""Bound the gains from accelerating the end of a frozen cold 64K run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean


TARGETS_SHA = "ee6bf3e1deb5bc6fbed92f03aa97448e0270b2629c9ca82fec791409e3f9366c"


def audit(stage, tools, targets, expected_receipt):
    raw_targets = targets.read_bytes()
    assert sha256(raw_targets).hexdigest() == TARGETS_SHA
    thresholds, = (row["metrics"] for row in json.loads(raw_targets)["profiles"] if row["input_tokens"] == 65536)
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams, accepted_sha = reader(receipt, load_times, 65536)
    assert accepted_sha == expected_receipt
    rows = sorted(streams.values(), key=lambda row: row[-1])
    assert len(rows) == 32
    start = min(row[0] for row in rows)
    end = rows[-1][-1]
    last_first = max(row[1] for row in rows)
    tps_limit = thresholds["output_tps"]["fusion_target"]
    ttft_limit = thresholds["ttft_mean_ms"]["fusion_target"]
    tpot_limit = thresholds["tpot_mean_ms"]["fusion_target"]
    mean_ttft = 1000 * mean(row[1] - row[0] for row in rows)
    mean_tpot = 1000 * mean((row[-1] - row[1]) / 1023 for row in rows)
    output_tokens = len(rows) * 1024
    scenarios = []
    for remaining in (1, 2, 4):
        cutoff = max(last_first, rows[-remaining-1][-1])
        new_tps = output_tokens / (cutoff - start)
        new_mean_tpot = 1000 * mean((min(row[-1], cutoff) - row[1]) / 1023 for row in rows)
        scenarios.append({"remaining_request_limit": remaining, "maximum_wall_reduction_s": end - cutoff,
                          "optimistic_output_tps": new_tps, "optimistic_mean_tpot_ms": new_mean_tpot,
                          "throughput_target_met_in_ceiling": new_tps >= tps_limit,
                          "mean_tpot_target_met_in_ceiling": new_mean_tpot <= tpot_limit})
    return {"scope": "Idealized removal of post-first-token time after all requests have a first token. Output count and earlier timestamps are held fixed. Ceilings do not predict an implementation's performance.",
            "accepted_sha256": accepted_sha, "frozen_targets_sha256": TARGETS_SHA,
            "observed_output_tps": output_tokens / (end - start), "observed_mean_ttft_ms": mean_ttft,
            "observed_mean_tpot_ms": mean_tpot, "target_output_tps": tps_limit,
            "target_mean_ttft_ms": ttft_limit, "target_mean_tpot_ms": tpot_limit,
            "minimum_wall_savings_for_tps_s": max(0, end - start - output_tokens / tps_limit),
            "minimum_total_post_first_savings_for_mean_tpot_request_s": max(0, mean_tpot - tpot_limit) * 1023 * len(rows) / 1000,
            "scenarios": scenarios}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "tools", "targets"):
        parser.add_argument(key, type=Path)
    parser.add_argument("expected_receipt")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
