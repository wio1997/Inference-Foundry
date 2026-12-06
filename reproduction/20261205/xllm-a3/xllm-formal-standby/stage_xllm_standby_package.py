"""Reuse byte-identical files from a prepared A3 runtime on a standby node."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(root):
    entries = {}
    for folder, dirs, files in os.walk(root):
        current = Path(folder)
        for name in sorted(dirs + files):
            path = current / name
            relative = path.relative_to(root).as_posix()
            details = path.lstat()
            if stat.S_ISLNK(details.st_mode):
                dest = os.readlink(path)
                if PurePosixPath(dest).is_absolute() or ".." in PurePosixPath(dest).parts:
                    raise ValueError(f"Non-local package symlink at {relative}")
                entries[relative] = {"symlink": dest}
            elif stat.S_ISREG(details.st_mode):
                entries[relative] = {"sha256": fingerprint(path), "mode": stat.S_IMODE(details.st_mode),
                                     "bytes": details.st_size}
            elif not stat.S_ISDIR(details.st_mode):
                raise ValueError(f"Unsupported package entry at {relative}")
    return dict(sorted(entries.items()))


def load(path):
    return json.loads(path.read_text())


def materialize(expected, reusable, base, overlay, target):
    target.mkdir(parents=True)
    copied = 0
    for key, metadata in expected.items():
        relative = PurePosixPath(key)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Invalid package entry {key!r}")
        src = base / relative
        if reusable.get(key) != metadata:
            src = overlay / relative
            copied += 1
        dst = target / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if "symlink" in metadata:
            if os.readlink(src) != metadata["symlink"]:
                raise ValueError(f"Symlink has changed at {key}")
            dst.symlink_to(metadata["symlink"])
        else:
            os.link(src, dst, follow_symlinks=False)
    if manifest(target) != expected:
        raise ValueError("The assembled package differs from the primary manifest")
    return {"total_entries": len(expected), "transferred_entries": copied, "reused_entries": len(expected) - copied}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    scan = actions.add_parser("scan")
    scan.add_argument("package", type=Path)
    delta = actions.add_parser("delta")
    delta.add_argument("expected", type=Path)
    delta.add_argument("reusable", type=Path)
    build = actions.add_parser("build")
    for label in ("expected", "reusable", "existing", "overlay", "target"):
        build.add_argument(label, type=Path)
    args = parser.parse_args()
    if args.action == "scan":
        print(json.dumps(manifest(args.package.resolve())))
    elif args.action == "delta":
        expected, reusable = load(args.expected), load(args.reusable)
        for path, metadata in expected.items():
            if reusable.get(path) != metadata:
                sys.stdout.buffer.write(os.fsencode(path) + b"\0")
    else:
        result = materialize(load(args.expected), load(args.reusable), args.existing, args.overlay, args.target)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
