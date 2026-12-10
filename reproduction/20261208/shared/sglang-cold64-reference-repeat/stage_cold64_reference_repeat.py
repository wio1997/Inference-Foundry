"""Re-run the admitted cold-64K configuration with fresh serving state."""

import argparse
import json
from pathlib import Path

from stage_graph_query_readback import stage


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
    proof = stage(control, candidate, args.accepted_sha256, args.launch_sha256, args.inputs_sha256,
                  build_backend=None, run_label="reference-repeat")
    assert proof["candidate_backend_sha256"] == proof["reference_backend_sha256"]
    print(json.dumps(proof, indent=2))
