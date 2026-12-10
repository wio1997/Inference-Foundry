"""Bind the 64K formal phases to the activated tail path and fixed answers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PROFILE=65536
QUALITY="bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def qualify(sqlite_receipt, formal_hits, paired):
    doc=json.loads(sqlite_receipt.read_bytes())
    hits=json.loads(formal_hits.read_bytes())
    summary=json.loads(paired.read_bytes())
    phases={(phase["input_tokens"],phase["phase"]):phase for phase in doc["phases"]}
    assert set(phases)=={(PROFILE,"warmup"),(PROFILE,"formal")}
    assert all(not row["steady_activity"]["observed_activity"] for row in phases.values())
    assert hits["accepted_phases_sha256"]==summary["candidate_accepted_sha256"]
    assert hits["fixed_answer_sha256"]==summary["quality_sha256"]==QUALITY
    assert set(map(int,hits["formal_marker_counts_by_rank"]))==set(range(16))
    assert max(hits["observed_common_dispatch_rows"])<=32
    assert max(hits["observed_local_rows"])<=max(hits["observed_common_dispatch_rows"])
    assert abs(phases[(PROFILE,"formal")]["output_tokens_per_s"]-summary["metrics"]["candidate"]["output_tps"])<1e-6
    doc["fixed_answer_quality"]=[{"input_tokens":PROFILE,"fixed_answer_exact":16,
                                  "short_positive_controls_exact":2,"receipt_sha256":QUALITY}]
    doc["tail_route_proof"]={
        "source_sqlite_sha256":sha256(sqlite_receipt.read_bytes()).hexdigest(),
        "paired_audit_sha256":sha256(paired.read_bytes()).hexdigest(),
        "formal_hits_sha256":sha256(formal_hits.read_bytes()).hexdigest(),
        "common_dispatch_rows":hits["observed_common_dispatch_rows"],
        "local_sender_rows":hits["observed_local_rows"],
    }
    return doc


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("sqlite_receipt","formal_hits","paired"):
        parser.add_argument(name,type=Path)
    print(json.dumps(qualify(**vars(parser.parse_args())),indent=2))
