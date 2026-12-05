"""Verify exported sources against a pinned Git tree and restore its blob objects."""

import argparse
import hashlib
import os
import subprocess
import zlib
from pathlib import Path


def restore_objects(worktree: Path, revision: str) -> int:
    git = ['git', '-C', str(worktree)]
    gitdir = Path(subprocess.check_output([*git, 'rev-parse', '--absolute-git-dir'], text=True).strip())
    entries = subprocess.check_output([*git, 'ls-tree', '-rz', '--full-tree', revision])
    checked = 0
    for entry in entries.split(b'\0'):
        if not entry:
            continue
        fields, name = entry.split(b'\t', 1)
        mode, object_type, expected = fields.decode('ascii').split()
        if object_type != 'blob':
            continue
        path = worktree / os.fsdecode(name)
        if mode == '120000':
            data = os.fsencode(os.readlink(path))
        else:
            data = path.read_bytes()
        header = f'blob {len(data)}\0'.encode('ascii')
        actual = hashlib.sha1(header + data).hexdigest()
        if actual != expected:
            raise ValueError(f'{path} is {actual}, expected {expected}')
        target = gitdir / 'objects' / expected[:2] / expected[2:]
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            temp = target.with_name(target.name + '.task18-next')
            temp.write_bytes(zlib.compress(header + data))
            temp.replace(target)
        checked += 1
    if not checked:
        raise ValueError('No source blobs were verified')
    return checked


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worktree', type=Path)
    parser.add_argument('revision')
    args = parser.parse_args()
    checked = restore_objects(args.worktree.resolve(strict=True), args.revision)
    print(f'{args.revision}: verified and restored {checked} Git blobs')
