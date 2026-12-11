"""Stage the same cold-64K candidate with an observed-baseline idle HBM gate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from stage_local_prefill_query import once, stage


def prepare(control, candidate, accepted_hash, launch_hash, inputs_hash, idle_hbm_mib):
    from stage_fuseep_batch_validation_formal import read_manifest

    assert 0 < idle_hbm_mib < 16384
    proof = stage(control, candidate, accepted_hash, launch_hash, inputs_hash)
    formal = candidate / "run_sglang_a3_tail_formal.sh"
    old = "TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node"
    new = f"TASK18_MAX_IDLE_HBM_MIB={idle_hbm_mib} acquire_910c_node"
    formal.write_text(once(formal.read_text(), old, new))
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    entries[formal.name] = sha256(formal.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash", "-n", str(formal)], cwd=candidate, check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "retry_max_idle_hbm_mib": idle_hbm_mib, "formal_controller_sha256": entries[formal.name]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate"):
        parser.add_argument(key, type=Path)
    for key in ("accepted_hash", "launch_hash", "inputs_hash"):
        parser.add_argument(key)
    parser.add_argument("idle_hbm_mib", type=int)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
