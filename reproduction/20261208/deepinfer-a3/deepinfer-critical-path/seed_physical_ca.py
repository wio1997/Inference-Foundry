"""Copy Triton artifacts from the measured parent without runtime state."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def seed(source, destination, overlay, profile=131072):
    if profile not in (32768, 65536, 131072, 262144):
        raise ValueError(f"Unsupported seed profile: {profile}")
    manifest = json.loads(overlay.read_bytes())
    formal = source / f"aisbench/formal_{profile}_validated.json"
    phase = json.loads(formal.read_bytes())
    request = phase["request"]
    if not phase["steady_activity_passed"] or not request["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("The seed source did not finish a steady formal window")
    if (request["input_tokens"], request["successful"], request["output_tokens"]) != (profile, 32, 1024):
        raise ValueError("The seed source has an unexpected phase shape")
    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
    if (source / "gpu-memory-utilization.txt").read_bytes() != (destination / "gpu-memory-utilization.txt").read_bytes():
        raise ValueError("The seed source has a different memory configuration")

    before, after = source / "triton", destination / "triton"
    after.mkdir()
    files = {}
    for path in sorted(before.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link in the Triton cache")
        if not path.is_file() or path.suffix in (".lock", ".tmp"):
            continue
        relative = path.relative_to(before)
        target = after / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        files[str(relative)] = digest(target)
    if not any(name.endswith(".npubin") for name in files):
        raise ValueError("The seed contains no Ascend kernel binaries")
    receipt = {
        "parent_formal_sha256": digest(formal),
        "experimental_model_overlay_sha256": digest(overlay),
        "compiled_files_sha256": files,
    }
    (destination / "physical-ca-compile-seed.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    seed(
        *(Path(value).resolve(strict=True) for value in sys.argv[1:]),
        profile=int(os.environ.get("TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE", "131072")),
    )
