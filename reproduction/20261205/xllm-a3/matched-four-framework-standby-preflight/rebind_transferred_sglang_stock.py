"""Rebind a transferred, verified SGLang stock runtime to a new private stage."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


REPLAY_FLAGS = "1db7382fac827885dee20b7b3d799489d292acd045806bab48fe70e7134e5f15"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def rebind(old, stage):
    import shlex

    runtime = stage / "stock/runtime"
    compiled = runtime / "standby-launch-argv.json"
    review = stage / "stock/launch-preflight.json"
    receipt = json.loads(review.read_bytes())
    before = compiled.read_bytes()
    if sha256(before).hexdigest() != receipt["preflight_argv_sha256"]:
        raise ValueError("Transferred stock launch differs from its signed input")
    argv = json.loads(before)
    if argv[:2] != ["docker", "run"] or IMAGE not in argv or "sglang.launch_server " not in argv[-1]:
        raise ValueError("Expected the retained SGLang stock launcher")
    flags = argv[-1]
    if sha256(shlex.join(shlex.split(flags)).encode()).hexdigest() != REPLAY_FLAGS:
        raise ValueError("The serving parameters changed")
    relocated = 0
    root_mount = 0
    for i in range(1, len(argv)):
        if argv[i - 1] != "-v":
            continue
        src, _, suffix = argv[i].partition(":")
        source = Path(src)
        if not source.is_relative_to(old):
            continue
        local = stage / source.relative_to(old)
        if not local.exists():
            raise ValueError(f"Transferred runtime is missing a mount: {suffix}")
        local.resolve(strict=True).relative_to(stage)
        argv[i] = f"{local}:{suffix}"
        relocated += 1
        if suffix == "/task:ro":
            if local != runtime:
                raise ValueError("Unexpected stock task root")
            root_mount += 1
    if root_mount != 1 or argv[-1] != flags or any(str(old) in word for word in argv):
        raise ValueError("The isolated stock launcher still refers to the donor")
    updated = (json.dumps(argv, indent=2) + "\n").encode()
    compiled.write_bytes(updated)
    receipt["peer_argv_preimage_sha256"] = sha256(before).hexdigest()
    receipt["preflight_argv_sha256"] = sha256(updated).hexdigest()
    review.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({
        "relocated_mounts": relocated,
        "serving_flags_sha256": REPLAY_FLAGS,
        "candidate_argv_sha256": receipt["preflight_argv_sha256"],
        "deployment_image": IMAGE,
        "no_previous_benchmark_outputs": not (runtime / "results").exists(),
    }, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("stage", type=Path)
    args = cli.parse_args()
    rebind(args.original, args.stage.resolve(strict=True))
