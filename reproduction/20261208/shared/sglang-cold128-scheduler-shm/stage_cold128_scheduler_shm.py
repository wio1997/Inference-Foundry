"""Apply the qualified single-host CPU exchange to an admitted long-context arm."""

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
CONTROLS = {
    32768: ("48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6",
            "13db06bad00ebed6516f4cf8f2e5a11336bcccfd0f06eb1bd139985ca7a6c95c",
            "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c",
            "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"),
    131072: (CONTROL_LAUNCH, CONTROL_INPUTS, CONTROL_ACCEPTED, CONTROL_QUALITY),
    262144: ("633400f9520fc6fefb725f6e96acaad1eaa057bd7d1b429ee07459a473655b85",
             "eece2930cec5ea94532babd5e71c9e8f3597c2b2feb0543e8f1ccb26c7cd2781",
             "1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8",
             "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96"),
}
SOURCE_TRANSITIONS = {
    32768: {},
    131072: {ROUTER: (TRANSFER_ROUTER, MEASURED_ROUTER)},
    262144: {
        "runtime/compat/runtime/g31/engram_gate_a3.py": (
            "e95a7bab9b5bebec43c753589252802bc055d3cd81bb2af6ccd765f16ef853a9",
            "546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5",
        ),
        "runtime/compat/runtime/g33/engram_npu_uva.py": (
            "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf",
            "6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387",
        ),
    },
}


def prepare(control, candidate, source, library, profile=PROFILE):
    assert not any(candidate.iterdir())
    assert (control / "formal.exit").read_text().strip() == "0"
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    launch_sha, inputs_sha, accepted_sha, quality_sha = CONTROLS[profile]
    pins = {control / "launch.sh": launch_sha, control / "inputs.sha256": inputs_sha,
            accepted: accepted_sha, control / f"fixed-answer-{profile}.json": quality_sha,
            library: LIBRARY}
    assert all(digest(path) == value for path, value in pins.items())
    original = shlex.split((control / "launch.sh").read_text())
    engine = shlex.split(original[-1])
    assert IMAGE in original
    if profile == PROFILE:
        assert "--enable-dynamic-batch-tokenizer" in engine
    for flag, value in (("--tp-size", "16"), ("--dp-size", "4")):
        assert engine[engine.index(flag) + 1] == value
    assert not any(arg.startswith("SGLANG_TASK18_DP_SYNC_SHM=") for arg in original)
    mapping_flag = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(arg[len(mapping_flag):]).relative_to("/task") for arg in original if arg.startswith(mapping_flag))
    output = Path(json.loads((control / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    allowed = relocation.RELATIVE_STAGE_FILES
    transfer = relocation.read_manifest(control / "transfer-files.sha256")
    effective = relocation.read_manifest(control / "inputs.sha256")
    expected = SOURCE_TRANSITIONS[profile]
    measured = {name for name in transfer.keys() & effective.keys()
                if transfer[name] != effective[name] and name not in allowed}
    assert measured == set(expected)
    for name, (old, pinned) in expected.items():
        assert transfer[name] == old and effective[name] == digest(control / name) == pinned
    # These admitted overlays postdate the original transfer and are pinned independently.
    relocation.RELATIVE_STAGE_FILES = allowed | measured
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
        "reference_launch_sha256": launch_sha, "frozen_input_files": files, "compile_seed_files": seeds,
    }, profile)
    return {"input_tokens": profile, "reference_accepted_sha256": accepted_sha,
            "reference_fixed_answers_sha256": quality_sha,
            "measured_overlay_digests": {name: effective[name] for name in sorted(measured)}, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "source", "library"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=int, choices=tuple(CONTROLS), default=PROFILE)
    args = parser.parse_args()
    print(json.dumps(prepare(*(p.resolve(strict=True) for p in (args.control, args.candidate, args.source, args.library)),
                             profile=args.profile), indent=2))
