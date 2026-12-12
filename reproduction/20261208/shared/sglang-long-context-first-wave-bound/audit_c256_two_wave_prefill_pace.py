"""Bound first-wave improvements from removing observed Prefill pacing drift."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from audit_first_wave_prefill_pace import analyze


PINS = {
    "two_wave": ("823e267f10237a796f4c11a61754977bc5092a9344fee86e507764bf7f90b302",
                 "7e07511a8f8cf880d57ab81bb0d7db69a52cf75f506bcc0bde2792d330508778",
                 "3fbd6f284ebc1c1466a2c71bcd985f381a624b7a79a8c56396fc4cc9a9627af8"),
    "two_wave_tokenizer": ("d00c5567e03e2eba8f862c19e8233c2c1a41cef69696feca266a65e6d08b3947",
                           "cb68c9ed5dac3f755a9649a286cbc14606eefb313fa0774fd117824424f91863",
                           "dfcd15752700e0638471c7ddccb67f8dc6447c1ab831c622bd7ff3f877e06913"),
}
TARGETS = "ee6bf3e1deb5bc6fbed92f03aa97448e0270b2629c9ca82fec791409e3f9366c"
PAIR_SHA = "7502b4295305308ae2ca07b2252cc94cf9d128eb6c959fa3ecebb7636ee93029"


def audit(two_wave, two_wave_tokenizer, targets, pair):
    raw_targets, raw_pair = targets.read_bytes(), pair.read_bytes()
    assert (sha256(raw_targets).hexdigest(), sha256(raw_pair).hexdigest()) == (TARGETS, PAIR_SHA)
    grid = json.loads(raw_targets)["profiles"]
    profile, = (row for row in grid if row["input_tokens"] == 262144)
    limit = profile["metrics"]["ttft_mean_ms"]["fusion_target"]
    paired = json.loads(raw_pair)
    output = {}
    for mode, stage in (("two_wave", two_wave), ("two_wave_tokenizer", two_wave_tokenizer)):
        assert paired[mode]["accepted_phases_sha256"] == PINS[mode][0]
        timing = analyze(stage, expected_routing=PINS[mode][:2], expected_log=PINS[mode][2])
        per_dp = timing["per_dp"]
        first_mean = mean(advance for row in per_dp.values()
                          for advance in (0.0, *row["model_later_blocks_cumulative_advance_s"]))
        ttft_gap = max(0.0, (paired[mode]["metrics"]["mean_ttft_ms"] - limit) / 1000)
        output[mode] = {**timing, "modeled_first_wave_mean_advance_s": first_mean,
                        "modeled_overall_mean_advance_s": first_mean / 2,
                        "observed_overall_mean_ttft_gap_s": ttft_gap,
                        "residual_gap_s_after_modeled_advance": max(0.0, ttft_gap - first_mean / 2)}
    return {"scope": "Repeat each DP's first prefill block interior pacing for its next three initial requests. Keep inter-request boundaries, all refill times, and non-TTFT metrics fixed in this arithmetic model.",
            "paired_audit_sha256": PAIR_SHA, "frozen_targets_sha256": TARGETS, **output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("two_wave", "two_wave_tokenizer", "targets", "pair"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
