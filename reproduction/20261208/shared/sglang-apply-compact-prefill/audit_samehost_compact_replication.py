"""Audit a fresh control/compact pair and report compact hits in its scoring window."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from audit_compact_samehost import activation
from audit_local_query_peer_pair import audit


def replicate(root, tools):
    pair = audit(root, tools)
    stage = root / "candidate"
    helpers = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    qualifying = json.loads(helpers["accepted"](stage).read_bytes())
    row, = (r for r in qualifying["phase_checks"] if r["phase"] == "formal" and r["input_tokens"] == 65536)
    clock = row["SQLite_timestamp_contract"]
    native = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    proof = json.loads((root / "compact-arm-proof.json").read_bytes())
    assert sha256((stage / "launch.sh").read_bytes()).hexdigest() == proof["candidate_launch_sha256"]
    assert all(sha256((stage / name).read_bytes()).hexdigest() == pin
               for name, pin in proof["altered_sources"].items())
    pair["compact_activation"] = activation(native, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    return pair


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "tools"):
        p.add_argument(key, type=Path)
    print(json.dumps(replicate(**vars(p.parse_args())), indent=2, allow_nan=False))
