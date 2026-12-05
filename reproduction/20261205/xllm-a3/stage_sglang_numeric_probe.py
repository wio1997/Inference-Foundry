"""Stage untimed numerical checks in a separate two-donor SGLang runtime."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from stage_sglang_two_donor_runtime import checksum, stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'fusion', 'recipe', 'parent'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assets = Path(__file__).resolve().parent
    patch = assets / 'sglang-a3-fusion-numeric-probe.patch'
    parent = args.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    shadow = Path(tempfile.mkdtemp(prefix='numeric-sources.', dir=parent))
    shutil.copytree(args.fusion.resolve(), shadow, dirs_exist_ok=True)
    receipt = shadow / 'fusion-source-receipt.json'
    state = json.loads(receipt.read_bytes())
    for filename, expected in state['source_files'].items():
        if checksum(shadow / filename) != expected['replacement_sha256']:
            raise ValueError(f'Unexpected fusion source: {filename}')
    subprocess.run(['git', 'apply', '-p4', '--check', str(patch)], cwd=shadow, check=True)
    subprocess.run(['git', 'apply', '-p4', str(patch)], cwd=shadow, check=True)
    for filename, hashes in state['source_files'].items():
        hashes['replacement_sha256'] = checksum(shadow / filename)
    state['patch_sha256'][patch.name] = checksum(patch)
    receipt.write_text(json.dumps(state, indent=2) + '\n')

    runtime = stage(args.baseline.resolve(), shadow, args.recipe.resolve(), parent)
    helper = Path('continuation_G95_replica_model_fix_20261115/candidate/fusion_numeric_probe.py')
    shutil.copyfile(assets / helper.name, runtime / helper)
    plan = runtime / 'asset-plan.json'
    current = json.loads(plan.read_bytes())
    current['files'][helper.as_posix()] = checksum(runtime / helper)
    plan.write_text(json.dumps(current, indent=2) + '\n')
    print(runtime)


if __name__ == '__main__':
    main()
