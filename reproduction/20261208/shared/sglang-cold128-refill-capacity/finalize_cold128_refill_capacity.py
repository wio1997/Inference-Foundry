"""Pair the audited cold 128K arms without restarting a completed service."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_cold128_dynamic_tokenizer import examine


def audit(reference, candidate, receipt):
    quality_files = [(stage / "fixed-answer-131072.json").read_bytes() for stage in (reference, candidate)]
    assert quality_files[0] == quality_files[1]
    quality = json.loads(quality_files[1])
    assert (len(quality["cases"]), len(quality["short_controls"])) == (16, 2)

    window = next(row["SQLite_timestamp_contract"] for row in json.loads(receipt.read_bytes())["phase_checks"]
                  if row["phase"] == "formal" and row["input_tokens"] == 131072)
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    route_source = (candidate / "runtime/refill_route_audit.jsonl").read_bytes()
    routes = sorted((row for row in map(json.loads, route_source.splitlines()) if first <= row["wall"] <= last),
                    key=lambda row: row["wall"])
    assert len(routes) == 32
    return {
        "baseline": examine(reference, True, 131072),
        "refill_capacity": examine(candidate, True, 131072),
        "route_reason_counts": dict(Counter(row["reason"] for row in routes)),
        "first_wave_route_reason_counts": dict(Counter(row["reason"] for row in routes[:16])),
        "fixed_answer_sha256": sha256(quality_files[1]).hexdigest(),
        "fixed_answer_exact": len(quality["cases"]),
        "short_positive_controls_exact": len(quality["short_controls"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "receipt"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
