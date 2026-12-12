"""Compute a sensitivity reference from the measured cold 64K SPS table."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


TABLE_SHA = "cd2499326717fc91217d4ca18effe750dda74da3569a8c5ae25546d3b95fbd60"
TARGETS_SHA = "e281f484a73e2d38cff85f5fa706fb26a7255a198439843f4519dadb24d694ff"


def audit(table, targets):
    table_raw, target_raw = table.read_bytes(), targets.read_bytes()
    assert sha256(table_raw).hexdigest() == TABLE_SHA and sha256(target_raw).hexdigest() == TARGETS_SHA
    profile, = (p for p in json.loads(target_raw)["profiles"] if p["input_tokens"] == 65536)
    gates = profile["metrics"]
    tps_ratio = gates["output_tps"]["fusion_target"] / gates["output_tps"]["fusion_measured"]
    tpot_ratio = gates["tpot_mean_ms"]["fusion_measured"] / gates["tpot_mean_ms"]["fusion_target"]
    data = json.loads(table_raw)
    rates = dict(zip(data["sample_batch_tokens"], data["sample_steps_per_sec"]))
    assert set(rates) == {5, 10, 15, 20}
    reference = 1000 / rates[20]
    comparisons = {}
    for rows, rate in sorted(rates.items()):
        if rows == 20:
            continue
        cost = 1000 / rate
        fraction = cost / reference
        comparisons[rows] = {
            "measured_ms_per_step": cost, "static_probe_step_difference_ms": reference - cost,
            "break_even_committed_token_fraction_if_step_rate_transferred": fraction,
            "fraction_for_minimum_tps_ratio_if_only_decode_and_all_steps_changed": fraction * tps_ratio,
            "fraction_for_mean_tpot_ratio_if_all_steps_changed": fraction * tpot_ratio,
        }
    return {"scope": "Sensitivity only. Measured static SPS cells vary requests per DP as well as graph size and use simulated acceptance. The fractions assume those rates transfer and that every relevant step changes. They do not establish the cost or acceptance of compact graphs at fixed concurrency.",
            "table_sha256": TABLE_SHA, "target_matrix_sha256": TARGETS_SHA,
            "measured_20_row_ms_per_step": reference, "target_tps_speed_ratio": tps_ratio,
            "target_mean_tpot_speed_ratio": tpot_ratio, "static_probe_comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("targets", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
