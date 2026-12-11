"""Attach the corrected compact candidate to the verified fresh peer pair."""

import argparse
import json
from pathlib import Path

import fix_local_query_shadow_gate as shadow
import stage_compact_formal_arm as compact


def prepare(root):
    binding_path = root / "peer-rebind.json"
    raw = binding_path.read_bytes()
    binding = json.loads(raw)
    controls = root / "control"
    assert compact.digest(controls / "launch.sh") == binding["control"]["rebound_launch_sha256"]
    stage = root / "candidate"
    launch_receipt = root / "compact-arm-proof.json"
    assert not launch_receipt.exists() and not (root / "peer-rebind-before-compact.json").exists()
    proof = compact.stage(root)
    launch_receipt.write_text(json.dumps(proof, indent=2) + "\n")
    backend = shadow.stage(stage, "compact", launch_receipt)
    proof = json.loads(launch_receipt.read_bytes())
    (root / "peer-rebind-before-compact.json").write_bytes(raw)
    binding["candidate"].update(rebound_launch_sha256=proof["candidate_launch_sha256"],
                                cached_inputs_sha256=proof["candidate_inputs_sha256"])
    binding_path.write_text(json.dumps(binding, indent=2) + "\n")
    assert compact.digest(controls / "launch.sh") == binding["control"]["rebound_launch_sha256"]
    return {"control_launch_sha256": binding["control"]["rebound_launch_sha256"], **backend}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(prepare(p.parse_args().root.resolve(strict=True)), indent=2))
