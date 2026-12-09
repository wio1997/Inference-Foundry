"""Rebind a selected serving launch to a clean, disposable runtime directory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


def digest(path):
    h = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local(stage, relative):
    path = stage / relative
    if not path.resolve().is_relative_to(stage):
        raise ValueError("A staged source would escape its directory")
    return path


def clone(reference, stage, binding):
    raw = (reference / "launch.sh").read_bytes()
    evidence = json.loads(binding.read_text())
    if sha256(raw).hexdigest() != evidence["control_launch_sha256_at_relocated_root"]:
        raise ValueError("The selected qualified launch changed")
    args = shlex.split(raw.decode())
    command = args[-1]
    selected = (reference / "inputs.sha256").read_text().splitlines()
    for line in selected:
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        original = reference / name
        if digest(original) != expected:
            raise ValueError(f"Selected runtime input drifted: {name}")
        path = local(stage, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or digest(path) != expected:
            shutil.copy2(original, path)
    model = Path((stage / "model.path").read_text().strip()).resolve(strict=True)
    rebased = external = 0
    for pos, arg in enumerate(args[:-1]):
        if arg not in ("-v", "--volume"):
            continue
        spec = args[pos + 1].split(":")
        source, target = Path(spec[0]), spec[1]
        mode = spec[2] if len(spec) == 3 else "rw"
        if target == "/model":
            if mode != "ro" or source.resolve(strict=True) != model:
                raise ValueError("The model mount differs from the selected runtime")
            continue
        if source.is_relative_to(reference):
            mapped = local(stage, source.relative_to(reference))
            if source.is_file():
                mapped.parent.mkdir(parents=True, exist_ok=True)
                if not mapped.is_file() or digest(mapped) != digest(source):
                    shutil.copy2(source, mapped)
            elif not mapped.is_dir():
                raise ValueError(f"Missing clean runtime directory for {target}")
            args[pos + 1] = ":".join([str(mapped), *spec[1:]])
            rebased += 1
        elif source.is_relative_to(reference.parent.parent):
            if mode != "ro" or not source.is_file():
                raise ValueError(f"Unexpected external task mount for {target}")
            mapped = local(stage, Path("selected-external") / f"{external}-{source.name}")
            mapped.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, mapped)
            args[pos + 1] = ":".join([str(mapped), *spec[1:]])
            external += 1

    if args[-1] != command:
        raise ValueError("Selected model arguments have changed")
    name = f"task18-sglang-bounded-peer-{stage.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = name
    tag, = (i for i, token in enumerate(args) if token.startswith("task18.run="))
    args[tag] = f"task18.run={name}"
    launch = stage / "launch.sh"
    launch.write_text(shlex.join(args) + "\n")
    (stage / "name").write_text(name + "\n")
    review_path = stage / "launch-review.json"
    review = json.loads(review_path.read_text())
    review["formal_launch_sha256"] = digest(launch)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    rebased_manifest = []
    for line in selected:
        prior, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        current = digest(local(stage, name))
        if name not in {"launch.sh", "name", "launch-review.json"} and current != prior:
            raise ValueError(f"Rebound selected input differs: {name}")
        rebased_manifest.append(f"{current}  {name}")
    (stage / "inputs.sha256").write_text("\n".join(rebased_manifest) + "\n")
    return {"selected_launch_sha256": sha256(raw).hexdigest(), "rebased_launch_sha256": digest(launch),
            "runtime_mounts": rebased, "external_provider_files": external, "selected_inputs": len(selected),
            "command_sha256": sha256(command.encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "stage", "binding"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(clone(*(getattr(args,k).resolve(strict=True) for k in ("reference","stage","binding"))), indent=2))
