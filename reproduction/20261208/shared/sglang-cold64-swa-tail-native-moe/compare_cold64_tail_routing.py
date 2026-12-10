"""Verify formal route windows for the matched cold64 tail comparison."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shlex


def inspect(root):
    accepted,=(root/"runtime/results/sglang").glob("*/accepted_phases.json")
    data=accepted.read_bytes()
    timing=next(row["SQLite_timestamp_contract"] for row in json.loads(data)["phase_checks"]
                if row["phase"]=="formal" and row["input_tokens"]==65536)
    first,last=timing["SQLite_first_request_wall"],timing["SQLite_last_request_wall"]
    audit=(root/"runtime/refill_route_audit.jsonl").read_bytes()
    rows=sorted((row for row in map(json.loads,audit.splitlines()) if first<=row["wall"]<=last),
                key=lambda row:row["wall"])
    assert len(rows)==32 and len({row["rid"] for row in rows})==32
    engine=shlex.split(shlex.split((root/"launch.sh").read_text())[-1])
    return {
        "accepted_phases_sha256":sha256(data).hexdigest(),
        "route_audit_sha256":sha256(audit).hexdigest(),
        "native_dynamic_tokenizer":"--enable-dynamic-batch-tokenizer" in engine,
        "first_16_route_span_s":rows[15]["wall"]-rows[0]["wall"],
        "last_initial_route_s":rows[15]["wall"]-first,
        "first_refill_route_s":rows[16]["wall"]-first,
        "first_wave_routes_by_dp":dict(Counter(row["selected"] for row in rows[:16])),
        "formal_routes_by_dp":dict(Counter(row["selected"] for row in rows)),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path)
    parser.add_argument("swa_tail",type=Path)
    args=parser.parse_args()
    print(json.dumps({key:inspect(root) for key,root in vars(args).items()},indent=2))
