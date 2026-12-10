"""Stage an eager-only host mirror candidate on the admitted cold-64K control."""

import argparse
import json
from pathlib import Path

from prepare_eager_query_mirror import render, verify
from stage_fuseep_batch_validation_formal import digest
from stage_graph_query_readback import stage


TAIL = "ed736af7b6d6a79cf66efa368be0711b1837faeada008e49ba6d96ed5008f02d"


def verify_width(code):
    proof = verify(code)
    assert proof["host_mirror_cases_without_device_read"] > 0
    return proof["query_width_checks"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("accepted_sha256")
    parser.add_argument("launch_sha256")
    parser.add_argument("inputs_sha256")
    args = parser.parse_args()
    control = args.control.resolve(strict=True)
    candidate = args.candidate.resolve(strict=True)
    assert digest(control / "overlay/a3_swa_tail_runtime.py") == TAIL
    proof = stage(control, candidate, args.accepted_sha256, args.launch_sha256, args.inputs_sha256,
                  build_backend=render, verify_backend=verify_width, run_label="eager-query-mirror")
    print(json.dumps(proof, indent=2))
