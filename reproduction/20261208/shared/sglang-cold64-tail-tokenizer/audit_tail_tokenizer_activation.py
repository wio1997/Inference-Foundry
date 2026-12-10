"""Separate the retained SWA-tail dispatch from the changed tokenizer switch."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def audit(candidate, accepted):
    src=accepted.read_bytes()
    clock=next(row["SQLite_timestamp_contract"] for row in json.loads(src)["phase_checks"]
               if row["phase"]=="formal" and row["input_tokens"]==65536)
    first,last=clock["SQLite_first_request_wall"],clock["SQLite_last_request_wall"]
    raw=(candidate/"runtime/baseline/sglang/server.log").read_bytes()
    rx=rb"TASK18_SWATAIL_NATIVE_MOE rank=(\d+) layer=(\d+) local_rows=(\d+) dispatch_rows=(\d+) step=(\d+) wall_ns=(\d+)"
    rows=[tuple(map(int,m)) for m in re.findall(rx,raw)]
    inside=[v for v in rows if first<=v[-1]/1e9<=last]
    counts=Counter(rank for rank,_,_,_,_,_ in inside)
    assert set(counts)==set(range(16))
    assert all(0<=local<=common<=32 and layer==20 for _,layer,local,common,_,_ in inside)
    return {"scope":"Scored-window SWA tail provider markers, one sample per sixteen live steps.",
            "formal_marker_counts_by_rank":dict(sorted(counts.items())),
            "observed_local_rows":sorted({local for _,_,local,_,_,_ in inside}),
            "observed_common_dispatch_rows":sorted({n for _,_,_,n,_,_ in inside}),
            "accepted_phases_sha256":sha256(src).hexdigest(),
            "fixed_answer_sha256":sha256((candidate/"fixed-answer-65536.json").read_bytes()).hexdigest()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("candidate","accepted"):
        parser.add_argument(field,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
