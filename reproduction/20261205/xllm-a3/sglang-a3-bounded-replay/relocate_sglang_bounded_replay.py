"""Relocate the measured bounded-replay runtime without changing serving options."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(data)
    return checksum.hexdigest()


def checked_launch(stage):
    launch = stage / "launch.sh"
    review = json.loads((stage / "launch-review.json").read_bytes())
    if digest(launch) != review["formal_launch_sha256"]:
        raise ValueError("The retained Docker launch did not match its review")
    args = shlex.split(launch.read_text())
    if args[:2] != ["docker", "run"] or "--enable-decoder-swa-bounded-replay" not in args[-1]:
        raise ValueError("Expected the scored bounded-replay configuration")
    return args, review


def pack(stage):
    args, review = checked_launch(stage)
    external = stage / "external-inputs"
    external.mkdir()
    objects = []
    for i in range(1, len(args)):
        if args[i - 1] != "-v":
            continue
        src, destination, *options = args[i].split(":")
        source = Path(src)
        if source.is_relative_to(stage):
            source.resolve(strict=True).relative_to(stage)
        elif source.is_relative_to(stage.parent) and destination != "/model":
            if options != ["ro"] or not source.is_file():
                raise ValueError(f"Unexpected peer-specific mount: {destination}")
            target = external / f"{len(objects)}-{source.name}"
            shutil.copy2(source, target)
            objects.append({"original_spec": args[i], "relative": str(target.relative_to(stage)), "sha256": digest(target)})
    report = {"source_stage": str(stage), "external_mounts": objects, "launch_sha256": review["formal_launch_sha256"]}
    (stage / "relocation-inputs.json").write_text(json.dumps(report, indent=2) + "\n")


def verify_model_controls(model, manifest):
    lines = manifest.read_text().splitlines()
    if not lines:
        raise ValueError("Checkpoint controls manifest is empty")
    for line in lines:
        expected, name = line.split(maxsplit=1)
        asset = (model / name).resolve(strict=True)
        asset.relative_to(model)
        if digest(asset) != expected:
            raise ValueError(f"The relocated model checkpoint differs: {name}")


def rebind(stage, model_root=None, model_controls=None):
    args, review = checked_launch(stage)
    record = json.loads((stage / "relocation-inputs.json").read_bytes())
    if record["launch_sha256"] != review["formal_launch_sha256"]:
        raise ValueError("The transfer manifest did not describe the reviewed launch")
    source_stage = Path(record["source_stage"])
    replacements = {entry["original_spec"]: entry for entry in record["external_mounts"]}
    model_mounts = 0
    relocated = 0
    used_external = set()
    serving_flags = args[-1]
    recorded_model = Path((stage / "model.path").read_text().strip())
    assets_state_path = stage / "runtime/assets-state.json"
    assets_state = json.loads(assets_state_path.read_bytes())
    if assets_state["phase"] != "assets_prepared" or Path(assets_state["model"]) != recorded_model:
        raise ValueError("The frozen benchmark model state does not match the launch input")
    if model_root is not None:
        verify_model_controls(model_root, model_controls)
    for i in range(1, len(args)):
        if args[i - 1] != "-v":
            continue
        spec = args[i]
        source_text, suffix = spec.split(":", 1)
        source = Path(source_text)
        if source.is_relative_to(source_stage):
            local = stage / source.relative_to(source_stage)
            local.resolve(strict=True).relative_to(stage)
            args[i] = f"{local}:{suffix}"
            relocated += 1
        elif spec in replacements:
            entry = replacements[spec]
            local = stage / entry["relative"]
            local.resolve(strict=True).relative_to(stage)
            if digest(local) != entry["sha256"]:
                raise ValueError("A provider mount changed during transfer")
            args[i] = f"{local}:{suffix}"
            used_external.add(spec)
        elif suffix == "/model:ro":
            if model_root is None and source.resolve(strict=True) != recorded_model.resolve(strict=True):
                raise ValueError("The model mount differs from the scored checkpoint")
            if model_root is not None:
                if source != recorded_model:
                    raise ValueError("The frozen mount and model path disagree")
                args[i] = f"{model_root}:{suffix}"
            model_mounts += 1
        elif source.is_relative_to(source_stage.parent):
            raise ValueError(f"Missing relocated mount for {suffix}")
    if used_external != set(replacements) or model_mounts != 1:
        raise ValueError("The retained mount set changed")
    name = f"task18-sglang-bounded-peer-{stage.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = name
    label, = (i for i, token in enumerate(args) if token.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    if args[-1] != serving_flags:
        raise ValueError("The retained serving command changed")
    launch = stage / "launch.sh"
    launch.write_text(shlex.join(args) + "\n")
    (stage / "name").write_text(name + "\n")
    if model_root is not None:
        (stage / "model.path").write_text(str(model_root) + "\n")
        assets_state["model"] = str(model_root)
        assets_state_path.write_text(json.dumps(assets_state, indent=2) + "\n")
    review["formal_launch_sha256"] = digest(launch)
    (stage / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(json.dumps({
        "mounts_relocated": relocated, "provider_mounts_verified": len(used_external),
        "serving_flags_sha256": sha256(serving_flags.encode()).hexdigest(),
        "final_launch_sha256": review["formal_launch_sha256"],
        "input_manifest_sha256": review["input_manifest_sha256"],
        "benchmark_assets_state_sha256": digest(assets_state_path),
    }, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("pack", "rebind"))
    cli.add_argument("stage", type=Path)
    cli.add_argument("--model-root", type=Path)
    cli.add_argument("--model-controls", type=Path)
    args = cli.parse_args()
    if bool(args.model_root) != bool(args.model_controls) or (args.operation == "pack" and args.model_root):
        cli.error("Model-root relocation requires both the target directory and controls manifest")
    stage = args.stage.resolve(strict=True)
    if args.operation == "pack":
        pack(stage)
    else:
        model = args.model_root.resolve(strict=True) if args.model_root else None
        rebind(stage, model, args.model_controls)
