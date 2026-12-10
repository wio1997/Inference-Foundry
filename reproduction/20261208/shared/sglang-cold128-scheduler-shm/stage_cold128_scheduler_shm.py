"""Apply the qualified single-host CPU exchange to the admitted cold-128K arm."""

import argparse
import json
from pathlib import Path
import shlex

from stage_cold64_scheduler_shm import IMAGE, bind_shared_exchange
import stage_fuseep_batch_validation_formal as relocation
from stage_fuseep_batch_validation_formal import digest


PROFILE = 131072
CONTROL_LAUNCH = "ad48af8b6d2883773293ce78fa30824c066b89b171815a22b6a4770975a5cca3"
CONTROL_INPUTS = "51206f54a107aa9eadd76f52f038c4bf5dea5638a6bb5b9659bc3143e73be553"
CONTROL_ACCEPTED = "b6ecccedc7dda2e70628c3e1c647a1dc793c19ab4312241af4c67cc4b71e748c"
CONTROL_QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"
LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
ROUTER = "runtime/refill_route/balanced_refill.py"
TRANSFER_ROUTER = "e85083c8c667e8868575b59546cc25f4e43a5fd9dd358cde151427787396117b"
MEASURED_ROUTER = "5c68bf2f53a90e2b9bc910a65f52165651ba63f8b247076ff405c1529274f0b1"


def prepare(control, candidate, source, library):
    assert not any(candidate.iterdir())
    assert (control / "formal.exit").read_text().strip() == "0"
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    pins = {control / "launch.sh": CONTROL_LAUNCH, control / "inputs.sha256": CONTROL_INPUTS,
            accepted: CONTROL_ACCEPTED, control / f"fixed-answer-{PROFILE}.json": CONTROL_QUALITY,
            library: LIBRARY}
    assert all(digest(path) == value for path, value in pins.items())
    original = shlex.split((control / "launch.sh").read_text())
    engine = shlex.split(original[-1])
    assert IMAGE in original and "--enable-dynamic-batch-tokenizer" in engine
    for flag, value in (("--tp-size", "16"), ("--dp-size", "4")):
        assert engine[engine.index(flag) + 1] == value
    assert not any(arg.startswith("SGLANG_TASK18_DP_SYNC_SHM=") for arg in original)
    mapping_flag = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(arg[len(mapping_flag):]).relative_to("/task") for arg in original if arg.startswith(mapping_flag))
    output = Path(json.loads((control / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    transfer = relocation.read_manifest(control / "transfer-files.sha256")
    effective = relocation.read_manifest(control / "inputs.sha256")
    assert transfer[ROUTER] == TRANSFER_ROUTER
    assert effective[ROUTER] == digest(control / ROUTER) == MEASURED_ROUTER
    # The older transfer describes the router before the admitted refill experiment.
    # Its measured overlay is independently bound by CONTROL_INPUTS and CONTROL_ACCEPTED.
    allowed = relocation.RELATIVE_STAGE_FILES
    relocation.RELATIVE_STAGE_FILES = allowed | {ROUTER}
    try:
        files, seeds = relocation.immutable_inputs(control, candidate, original, output)
    finally:
        relocation.RELATIVE_STAGE_FILES = allowed
    args = original.copy()
    for i, item in enumerate(original[1:], 1):
        if original[i - 1] != "-v":
            continue
        host, dest, *mode = item.split(":")
        path = Path(host)
        if path.is_relative_to(control):
            copied = candidate / path.relative_to(control)
            if path.is_dir():
                copied.mkdir(parents=True, exist_ok=True)
            copied.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(copied), dest, *mode))
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    result = bind_shared_exchange(control, candidate, source, library, args, {
        "reference_launch_sha256": CONTROL_LAUNCH, "frozen_input_files": files, "compile_seed_files": seeds,
    }, PROFILE)
    return {"input_tokens": PROFILE, "reference_accepted_sha256": CONTROL_ACCEPTED,
            "measured_router_sha256": MEASURED_ROUTER,
            "reference_fixed_answers_sha256": CONTROL_QUALITY, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "source", "library"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(*(path.resolve(strict=True) for path in vars(args).values())), indent=2))
