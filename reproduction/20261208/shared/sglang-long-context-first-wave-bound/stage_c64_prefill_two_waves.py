"""Add the tested two-wave dispatch to the frozen shared-exchange cold 64K pair."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from stage_c256_prefill_two_waves import WRAPPER, render
from stage_cold64_replica_policy import PINS, WRAPPER as C64_WRAPPER_SHA
from stage_fuseep_batch_validation_formal import digest, read_manifest
from stage_graph_query_readback import stage as clone_formal


def stage(reference, arm, mode):
    proof = clone_formal(reference, arm, *PINS, build_backend=None, run_label=f"receive-{mode}")
    launch = arm / "launch.sh"
    args = shlex.split(launch.read_text())
    suffix = f":{WRAPPER}:ro"
    wrapper, = (Path(x[:-len(suffix)]).resolve(strict=True) for x in args if x.endswith(suffix))
    wrapper.relative_to(arm)
    assert digest(wrapper) == C64_WRAPPER_SHA
    assert "SGLANG_DSV41_FUSED_MOE_MAX_RECV_TOKENS=196608" in args
    assert "--enable-mixed-chunk" not in shlex.split(args[-1])
    if mode == "two-wave":
        wrapper.write_text(render(wrapper.read_bytes(), C64_WRAPPER_SHA))
        manifest = arm / "inputs.sha256"
        entries = read_manifest(manifest)
        entries[wrapper.relative_to(arm).as_posix()] = digest(wrapper)
        manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
        subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=arm, check=True)
    return {**proof, "mode": mode, "wrapper_sha256": digest(wrapper)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("arm", type=Path)
    parser.add_argument("mode", choices=("two-wave", "control"))
    args = parser.parse_args()
    print(json.dumps(stage(args.reference.resolve(strict=True), args.arm.resolve(strict=True), args.mode), indent=2))
