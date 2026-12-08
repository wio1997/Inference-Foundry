"""Reuse only compilation artifacts from the completed same-node quality service."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def copy_seed(previous, overlay, output):
    manifest = 'packed-overlay.sha256'
    expected = (overlay / manifest).read_bytes()
    if any((run / manifest).read_bytes() != expected for run in (previous, output)):
        raise ValueError('The measured quality and newly staged attention overlays differ')
    if (previous / 'gpu-memory-utilization.txt').read_bytes() != (output / 'gpu-memory-utilization.txt').read_bytes():
        raise ValueError('The same-node quality and formal memory configurations differ')
    source = previous / 'triton'
    target = output / 'triton'
    target.mkdir(exist_ok=False)
    files = {}
    for item in sorted(source.rglob('*')):
        if item.is_symlink():
            raise ValueError('A prior Triton cache artifact is a symlink')
        if not item.is_file() or item.suffix in ('.lock', '.tmp'):
            continue
        name = item.relative_to(source)
        destination = target / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(item, destination)
        files[str(name)] = hashlib.sha256(destination.read_bytes()).hexdigest()
    if not any(name.endswith('.npubin') for name in files):
        raise ValueError('No device compiler binaries in the same-node quality cache')
    (output / 'quality-compile-seed.json').write_text(json.dumps({
        'source_quality_sha256': hashlib.sha256((previous / 'quality.json').read_bytes()).hexdigest(),
        'source_overlay_sha256': hashlib.sha256((previous / manifest).read_bytes()).hexdigest(),
        'compiled_files_sha256': files,
    }, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ('previous', 'overlay', 'output'):
        cli.add_argument(label, type=Path)
    args = cli.parse_args()
    copy_seed(*(p.resolve(strict=True) for p in vars(args).values()))
