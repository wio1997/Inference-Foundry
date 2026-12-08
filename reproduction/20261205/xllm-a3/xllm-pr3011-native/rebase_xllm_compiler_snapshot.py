"""Relocate a copied Triton group index before sealing a replay seed."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rebase(run, recorded_run):
    cache = run / "cache/triton"
    replacements = {}
    for path in sorted(cache.glob("*/__grp__*.json")):
        if path.is_symlink():
            raise ValueError(f"Unexpected group symlink: {path.name}")
        group_relative = path.parent.relative_to(run)
        prior_dir = recorded_run / group_relative.as_posix()
        raw = path.read_bytes()
        index = json.loads(raw)
        children = index["child_paths"]
        if not children:
            raise ValueError(f"Empty Triton group: {path.name}")
        for name, value in children.items():
            child = path.parent / name
            if Path(name).name != name or PurePosixPath(value) != prior_dir / name:
                raise ValueError(f"Unexpected original group member: {name}")
            if child.is_symlink() or not child.is_file():
                raise ValueError(f"Missing regular group member: {name}")
        index["child_paths"] = {name: str(path.parent / name) for name in children}
        patched = (json.dumps(index, separators=(",", ":")) + "\n").encode()
        path.write_bytes(patched)
        replacements[str(path.relative_to(run))] = {"before": digest(raw), "after": digest(patched)}
    if not replacements:
        raise ValueError("No Triton group index was found")
    return replacements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("recorded_run", type=PurePosixPath)
    args = parser.parse_args()
    if not args.recorded_run.is_absolute():
        parser.error("The recorded run must be an absolute POSIX path")
    print(json.dumps(rebase(args.run.resolve(strict=True), args.recorded_run), indent=2))
