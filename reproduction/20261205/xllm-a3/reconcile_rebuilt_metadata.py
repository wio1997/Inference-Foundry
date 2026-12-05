"""Bind the width4 reproduction plan to its verified, regenerated operator JSON."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--foundry', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    references = args.foundry.resolve() / 'reproduction'
    runtime = args.runtime.resolve()
    target = runtime / 'asset-plan.json'
    original = target.read_text()
    plan = json.loads(original)
    receipts = read_json(runtime / 'operator-build-hashes.json')
    pins = read_json(references / '20261128' / 'replacement-sha256.json')
    changes = []
    for relative, prior in plan['files'].items():
        path = runtime / relative
        current = sha256(path)
        if current == prior:
            continue
        if path.suffix != '.json' or relative not in receipts or relative not in pins:
            raise ValueError(f'Unexpected unverified archive change: {relative}')
        if receipts[relative] != {'measured_sha256': pins[relative], 'rebuilt_sha256': current}:
            raise ValueError(f'Rebuild receipt and measured recipe disagree: {relative}')
        archived = [references / date / 'runtime' / relative for date in ('20261128', '20261116')]
        archived = [file for file in archived if file.is_file() and sha256(file) == prior]
        if len(archived) != 1:
            raise ValueError(f'Could not identify the pinned archived metadata: {relative}')
        before, after = read_json(archived[0]), read_json(path)
        for metadata in (before, after):
            metadata.pop('sha256', None)
            metadata.pop('filePath', None)
        if before != after:
            raise ValueError(f'Rebuilt operator metadata varies beyond source path and object hash: {relative}')
        changes.append({'path': relative, 'archived_sha256': prior, 'rebuilt_sha256': current})
        plan['files'][relative] = current

    if not changes:
        print('All plan files already match.')
        return
    if len(changes) != 4:
        raise ValueError(f'Expected four operator metadata replacements, found {len(changes)}')
    with (runtime / 'asset-plan-before-rebuild.json').open('x') as backup:
        backup.write(original)
    (runtime / 'verified-rebuild-reconcile.json').write_text(json.dumps({'changes': changes}, indent=2) + '\n')
    replacement = target.with_suffix('.json.part')
    replacement.write_text(json.dumps(plan, indent=2) + '\n')
    replacement.replace(target)


if __name__ == '__main__':
    main()
