"""Rebind a previously unfired Engram pair to a prepared 910C spare."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex


ARMS = ("original", "gate-enabled")
REPLACEMENT = '    acquire_910c_node "$pool" "$stage/npu-before.txt" 7200'
DEVICE_WAIT = '    acquire_910c_node "$pool" "$stage/npu-before.txt" "${TASK18_SGLANG_DEVICE_WAIT_SECONDS:-7200}"'


def checksum(path):
    hashed = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hashed.update(block)
    return hashed.hexdigest()


def write(path, value):
    pending = path.with_suffix(path.suffix + ".next")
    with pending.open("x") as stream:
        stream.write(value)
    pending.replace(path)


def relocate(stage, model):
    if (stage / "pair.exit").exists() or (stage / "pair.pid").exists():
        raise ValueError("Relocation requires an isolated pair with no jobs")
    original_preflight = json.loads((stage / "preflight.json").read_bytes())
    model_path = stage / "model.path"
    old_model = model_path.read_text().strip()
    normalized = []
    checked_mounts = {arm: [] for arm in ARMS}
    pending_updates = {model_path: str(model) + "\n"}
    for arm in ARMS:
        folder = stage / arm
        launch, name, path = (folder / item for item in ("launch.sh", "name", "runtime.path"))
        old_name, old_runtime = (item.read_text().strip() for item in (name, path))
        runtime = (folder / "runtime").resolve(strict=True)
        current = f"task18-sglang-engram-{stage.parent.parent.name.rsplit('.', 1)[-1]}-{arm}"
        assert checksum(launch) == original_preflight["arms"][arm]["launch_sha256"]
        assert old_runtime and Path(old_runtime).name == "runtime" and old_name
        argv = [token.replace(old_runtime, str(runtime)).replace(old_name, current)
                for token in shlex.split(launch.read_text())]
        for pos, option in enumerate(argv[:-1]):
            if option in ("-v", "--volume") and argv[pos + 1].split(":", 2)[:2] == [old_model, "/model"]:
                argv[pos + 1] = str(model) + argv[pos + 1][len(old_model):]
        mounts = [argv[pos + 1].split(":", 2) for pos, option in enumerate(argv[:-1])
                  if option in ("-v", "--volume")]
        for source, target, *mode in mounts:
            local = Path(source)
            if local.is_relative_to(runtime):
                expected = local.relative_to(runtime)
                if local.is_file():
                    checked_mounts[arm].append({
                        "target": target, "relative_input": str(expected), "sha256": checksum(local),
                    })
            if not local.exists():
                raise ValueError(f"Required mount target {target} is missing on the spare")
        assert not any(old_runtime in token for token in argv)
        assert not runtime.joinpath("baseline/sglang/server.log").exists()
        normalized.append([token.replace(str(runtime), "<RUNTIME>").replace(current, "<CONTAINER>") for token in argv])
        pending_updates.update({launch: shlex.join(argv) + "\n", name: current + "\n",
                                path: str(runtime) + "\n"})

    left, right = normalized
    if len(left) != len(right) or [(a,b) for a,b in zip(left,right) if a != b] != [
        ("SGLANG_NPU_FUSED_ENGRAM_GATE=0", "SGLANG_NPU_FUSED_ENGRAM_GATE=1"),
    ]:
        raise ValueError("Rebinding changed the experiment variables")
    if checked_mounts[ARMS[0]] != checked_mounts[ARMS[1]]:
        raise ValueError("Verified runtime file mounts differ across arms")
    runner = stage / "run_sglang_engram_gate_pair.sh"
    body = runner.read_text()
    if body.count(REPLACEMENT) != 1:
        raise ValueError("Expected exactly one device wait in the paired runner")
    pending_updates[runner] = body.replace(REPLACEMENT, DEVICE_WAIT, 1)
    for path, value in pending_updates.items():
        write(path, value)
    return {
        "only_launch_difference": ["SGLANG_NPU_FUSED_ENGRAM_GATE=0", "SGLANG_NPU_FUSED_ENGRAM_GATE=1"],
        "file_mounts_per_arm": len(checked_mounts[ARMS[0]]),
        "file_mount_digests": checked_mounts[ARMS[0]],
        "arm_launch_sha256": {arm: checksum(stage / arm / "launch.sh") for arm in ARMS},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    print(json.dumps(relocate(args.stage.resolve(strict=True), args.model.resolve(strict=True)), indent=2))
