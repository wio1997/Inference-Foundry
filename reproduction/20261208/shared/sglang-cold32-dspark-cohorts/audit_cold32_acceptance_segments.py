"""Locate the acceptance difference across generated-token regions."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from audit_cold32_dspark_cohorts import request_bindings


def audit(stage, audit_path):
    audited = json.loads(audit_path.read_bytes())
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = accepted.read_bytes()
    assert sha256(raw).hexdigest() == audited["accepted_phases_sha256"]
    phase, = (row for row in json.loads(raw)["phase_checks"] if row["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    keys = [row["input_sha256"] for row in audited["requests"]]
    assert len(keys) == len(set(keys)) == 32
    mapping = request_bindings(log, set(keys), clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    state_raw = (stage / "dspark-state.json").read_bytes()
    assert sha256(state_raw).hexdigest() == audited["native_state_sha256"]
    native = defaultdict(list)
    beyond = 0
    matched_rids = set(mapping.values())
    for record in json.loads(state_raw)["native_rows"]:
        rid = record["rid_sha256"]
        if rid not in matched_rids:
            continue
        pos = record["prefix_len"] - 32768
        if not 0 <= pos < 1024:
            beyond += 1
            continue
        native[(rid, pos // 256)].append(record)

    cohorts = {}
    for name, inputs in (("highest_tpot_eight", keys[:8]), ("remaining_twenty_four", keys[8:])):
        segments = []
        for bin_index in range(4):
            samples = [native[(mapping[sample], bin_index)] for sample in inputs if native[(mapping[sample], bin_index)]]
            assert samples, (name, bin_index)
            segments.append({
                "begin_generated_prefix_tokens": 256 * bin_index,
                "request_count": len(samples), "verify_rounds": sum(map(len, samples)),
                "median_per_request_mean_committed_tokens_per_verify": median(
                    mean(r["acc_len"] for r in records) for records in samples),
                "median_per_request_mean_correct_drafts_per_verify": median(
                    mean(r["correct_drafts"] for r in records) for records in samples),
            })
        cohorts[name] = segments
    return {"scope": "Descriptive segments of one instrumented cold 32K run. Use the native verify prefix offset and equal weight per request in each 256-token band.",
            "source_audit_sha256": sha256(audit_path.read_bytes()).hexdigest(),
            "native_records_outside_generated_prefix_window": beyond, **cohorts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("audit_path", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
