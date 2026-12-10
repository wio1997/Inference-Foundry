"""Bind the cold 128K repeat to quality and to unchanged observed route choices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def qualify(sqlite_export, paired, replay):
    raw = sqlite_export.read_bytes()
    receipt = json.loads(raw)
    comparison = json.loads(paired.read_bytes())
    validation = json.loads(replay.read_bytes())
    assert receipt["engine"] == "sglang"
    assert validation["accepted_phases_sha256"] == comparison["refill_capacity"]["accepted_phases_sha256"]
    assert validation["route_sha256"] == comparison["refill_capacity"]["route_log_sha256"]
    assert validation["mismatches"] == [] and sum(validation["all_route_reasons"].values()) == 71
    assert validation["scored_route_reasons"]["formal"] == comparison["route_reason_counts"]
    assert comparison["route_reason_counts"].get("fresh_headroom_after_repeated_full", 0) == 0
    for phase in receipt["phases"]:
        assert phase["input_tokens"] == 131072 and not phase["steady_activity"]["observed_activity"]
        assert sum(validation["scored_route_reasons"][phase["phase"]].values()) == phase["valid_requests"]
    formal, = receipt["formal_metrics"]
    assert formal == comparison["refill_capacity"]["formal_metrics"]
    assert (comparison["fixed_answer_exact"], comparison["short_positive_controls_exact"]) == (16, 2)
    receipt["fixed_answer_quality"] = [{
        "input_tokens":131072,
        "fixed_answer_exact":comparison["fixed_answer_exact"],
        "short_positive_controls_exact":comparison["short_positive_controls_exact"],
        "receipt_sha256":comparison["fixed_answer_sha256"],
    }]
    receipt["route_equivalent_repeat"] = {
        "source_sqlite_sha256":sha256(raw).hexdigest(),
        "paired_formal_sha256":sha256(paired.read_bytes()).hexdigest(),
        "original_route_replay_sha256":sha256(replay.read_bytes()).hexdigest(),
        "scope":"All observed route decisions reproduced by the admitted router. No uplift is attributed to the dormant trial rule.",
    }
    return receipt


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("sqlite_export","paired","replay"):
        cli.add_argument(name,type=Path)
    print(json.dumps(qualify(**vars(cli.parse_args())),indent=2))
