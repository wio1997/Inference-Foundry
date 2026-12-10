"""Measure how the Verify diagnostic control differs from the accepted 64K score."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


SCORED = "1f375085a35bdd3b5020cf7c454f600d110ecbf2eab2d5d8d63a7fa6e4dffeb5"


def compare(scored, control, verified, reader):
    proof = verified.read_bytes()
    counts = json.loads(proof)
    funcs = run_path(str(reader))
    baseline, first_base, old_sha = funcs["read"](scored)
    diagnostic, first_control, new_sha = funcs["read"](control)
    assert old_sha == SCORED and new_sha == counts["accepted_sha256"]
    assert baseline.keys() == diagnostic.keys() and first_base == first_control
    assert all(baseline[k]["id"] == diagnostic[k]["id"] for k in baseline)
    groups = {
        "first_wave": sorted(first_base),
        "refill": sorted(baseline.keys() - first_base),
    }
    scored_receipt, = scored.glob("runtime/results/sglang/*/accepted_phases.json")
    metrics, = json.loads(scored_receipt.read_bytes())["formal_metrics"]
    return {
        "scope": "Same inputs and one repeated run. The diagnostic arm enables native metrics "
                 "and captures terminal request counters. Aggregate difference alone does not "
                 "isolate observation overhead or prove a scheduling mechanism.",
        "scored_sha256": old_sha,
        "diagnostic_sha256": new_sha,
        "diagnostic_request_counts_sha256": sha256(proof).hexdigest(),
        "scored_output_tps": metrics["aggregate_output_tokens_per_s"],
        "diagnostic_output_tps": counts["formal_metrics_diagnostic"]["aggregate_output_tokens_per_s"],
        "cohorts": {name: funcs["summarize"](keys, baseline, diagnostic) for name, keys in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scored", "control", "verified", "reader"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
