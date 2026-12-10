"""Bind the existing one-step profiler to the admitted cold-128K run."""

import argparse
import json
from pathlib import Path

from dp_sync_shm import SharedExchange
from select_cold128_prefill_trace import ACCEPTED, PROFILE
from stage_cold64_mixed_diagnostic import stage
import stage_fuseep_batch_validation_formal as relocation


PINS = {
    "launch.sh": "7ec19f77ea25eb09015ff0b0cfca37cbd045af5aefaed4a8b4578c0d6ac0817a",
    "inputs.sha256": "0e2880cd470808dab33a43dd570337f23f4d89b0e3d4af95fcdacbc827296059",
    "fixed-answer-131072.json": "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a",
}
ROUTER = "runtime/refill_route/balanced_refill.py"
TRANSFER_ROUTER = "e85083c8c667e8868575b59546cc25f4e43a5fd9dd358cde151427787396117b"
MEASURED_ROUTER = "5c68bf2f53a90e2b9bc910a65f52165651ba63f8b247076ff405c1529274f0b1"
LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"


def copy_inputs(reference, candidate, args, output):
    transfer = relocation.read_manifest(reference / "transfer-files.sha256")
    effective = relocation.read_manifest(reference / "inputs.sha256")
    allowed = relocation.RELATIVE_STAGE_FILES
    differences = {key for key in transfer.keys() & effective.keys()
                   if transfer[key] != effective[key] and key not in allowed}
    assert differences == {ROUTER} and transfer[ROUTER] == TRANSFER_ROUTER
    assert effective[ROUTER] == relocation.digest(reference / ROUTER) == MEASURED_ROUTER
    relocation.RELATIVE_STAGE_FILES = allowed | differences
    try:
        return relocation.immutable_inputs(reference, candidate, args, output)
    finally:
        relocation.RELATIVE_STAGE_FILES = allowed


def prepare(reference, candidate, observers, original_binder, completion, target_path, profiler):
    accepted, = (reference / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert relocation.digest(accepted) == ACCEPTED
    target = json.loads(target_path.read_bytes())
    assert target["input_tokens"] == PROFILE and target["measurement_receipt_sha256"] == ACCEPTED
    result = stage(reference, candidate, observers, original_binder, completion, target_path, profiler,
                   pins=PINS, copy_inputs=copy_inputs, require_external_runner=False,
                   name_prefix="task18-sglang-cold128-first-wave-device")
    shm = candidate / "runtime/dp-sync-shm"
    state, library = shm / "exchange.bin", shm / "libdp_sync_shm.so"
    assert relocation.digest(library) == LIBRARY
    assert state.relative_to(candidate).as_posix() not in relocation.read_manifest(candidate / "inputs.sha256")
    assert not state.exists()
    exchange = SharedExchange(library, state, 16, 13, create=True)
    exchange.close()
    return {"reference_accepted_sha256": ACCEPTED, "shared_scheduler_exchange": LIBRARY, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "observers", "original_binder", "completion", "target_path", "profiler"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(**{key: value.resolve(strict=True) for key, value in vars(args).items()}), indent=2))
