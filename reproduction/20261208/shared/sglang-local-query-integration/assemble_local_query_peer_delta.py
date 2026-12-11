"""Ship one cold-64K control plus the differences, and verify standby inputs."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from shutil import copy2
import tarfile


DATA = re.compile(r"runtime/datasets/(?:formal|warmup)_input_(?:32768|65536|131072|262144)\.jsonl")


def digest(path):
    recorded = sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(1 << 20), b""):
            recorded.update(part)
    return recorded.hexdigest()


def inventory(path):
    items = {}
    for file in sorted(path.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"Unexpected symlink {file.relative_to(path)} in the pair")
        if file.is_file():
            items[file.relative_to(path).as_posix()] = digest(file)
    return items


def add_path(archive, path, member):
    archive.add(path, arcname=member, recursive=False)


def prepare(root, archive):
    control, candidate = (inventory(root / role) for role in ("control", "candidate"))
    datasets = {name: pin for name, pin in control.items() if DATA.fullmatch(name)}
    assert len(datasets) == 8 and all(candidate.get(name) == pin for name, pin in datasets.items())
    delta = {name: pin for name, pin in candidate.items() if control.get(name) != pin}
    directories = {role: sorted(file.relative_to(root / role).as_posix() for file in (root / role).rglob("*") if file.is_dir())
                   for role in ("control", "candidate")}
    manifest = {"control": control, "candidate": candidate, "datasets_on_peer": datasets, "candidate_delta": delta,
                "directories": directories}
    recorded = json.dumps(manifest, indent=2, allow_nan=False).encode()
    pending = archive.with_suffix(".next")
    with tarfile.open(pending, "w:gz") as bundle:
        for relative in directories["control"]:
            add_path(bundle, root / "control" / relative, "control/" + relative)
        for relative in sorted(control.keys() - datasets.keys()):
            add_path(bundle, root / "control" / relative, "control/" + relative)
        for relative in delta:
            add_path(bundle, root / "candidate" / relative, "candidate-delta/" + relative)
        for role in ("smoke-reference", "readiness-recipe"):
            for relative in inventory(root / role):
                add_path(bundle, root / role / relative, role + "/" + relative)
        add_path(bundle, root / "pair-proofs.json", "pair-proofs.json")
        member = tarfile.TarInfo("peer-delta-manifest.json")
        member.size = len(recorded)
        member.mode = 0o600
        bundle.addfile(member, io.BytesIO(recorded))
    pending.replace(archive)
    return {"control_files": len(control), "candidate_changes": len(delta), "datasets_reused": len(datasets),
            "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive)}


def restore(root, dataset_root):
    rules = json.loads((root / "peer-delta-manifest.json").read_bytes())
    control = root / "control"
    candidate = root / "candidate"
    candidate.mkdir()
    for name in rules["directories"]["candidate"]:
        target = candidate / name
        assert target.resolve().is_relative_to(candidate)
        target.mkdir(parents=True, exist_ok=True)
    for name, pin in rules["datasets_on_peer"].items():
        assert DATA.fullmatch(name)
        source = dataset_root / Path(name).name
        assert digest(source) == pin
        target = control / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)
    assert inventory(control) == rules["control"]
    delta = root / "candidate-delta"
    assert inventory(delta) == rules["candidate_delta"]
    for name, pin in rules["candidate"].items():
        base = delta if name in rules["candidate_delta"] else control
        source = base / name
        assert source.resolve(strict=True).is_relative_to(base) and digest(source) == pin
        target = candidate / name
        assert target.resolve().is_relative_to(candidate)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)
    assert inventory(candidate) == rules["candidate"]
    return {"control_files_verified": len(rules["control"]), "candidate_files_verified": len(rules["candidate"]),
            "datasets_verified": len(rules["datasets_on_peer"]), "manifest_sha256": digest(root / "peer-delta-manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "restore"))
    parser.add_argument("root", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    result = (prepare if args.mode == "prepare" else restore)(args.root.resolve(strict=True), args.other.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))
