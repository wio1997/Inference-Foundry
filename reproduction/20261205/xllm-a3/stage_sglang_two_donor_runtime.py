"""Prepare a fresh Foundry runtime with the verified two-donor source files."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


FLAGS = ('SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1', 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1')
CACHE_DIRS = {
    'TMPDIR', 'HF_HOME', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR',
    'TORCH_EXTENSIONS_DIR', 'PYTHONPYCACHEPREFIX', 'ASCEND_PROCESS_LOG_PATH',
    'ASCEND_WORK_PATH', 'SGLANG_G95_ROUTE_CAPTURE_DIR',
}


def load(path: Path):
    return json.loads(path.read_bytes())


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_verified(source: Path, target: Path, expected: str) -> None:
    if checksum(source) != expected:
        raise ValueError(f'Unexpected input fingerprint for {source.name}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def copy_native_assets(source: Path, target: Path) -> None:
    datasets = load(source / 'datasets/manifest.json')
    for item in datasets['profiles']:
        relative = Path(item['path']).relative_to('/task')
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / relative, dest)
    shutil.copyfile(source / 'datasets/manifest.json', target / 'datasets/manifest.json')

    replacements = load(source / 'operator-build-hashes.json')
    binaries = load(source / 'rebuilt-binary-hashes.json')
    actual_hashes = {entry['path']: entry['rebuilt_sha256'] for entry in binaries}
    actual_hashes.update({name: entry['rebuilt_sha256'] for name, entry in replacements.items()})
    for relative, expected in actual_hashes.items():
        copy_verified(source / relative, target / relative, expected)
    for receipt in ('operator-build-hashes.json', 'rebuilt-binary-hashes.json', 'assets-state.json', 'stage.json'):
        shutil.copyfile(source / receipt, target / receipt)


def prepare_runtime_dirs(argv: list[str], target: Path) -> None:
    for index, value in enumerate(argv[1:], start=1):
        if argv[index - 1] == '-e':
            name, _, path = value.partition('=')
            if name in CACHE_DIRS and path.startswith('/task/'):
                (target / path.removeprefix('/task/')).mkdir(parents=True, exist_ok=True)
    for name in ('mapping_audit', 'integration', 'projection_hits', 'smallHC_hits', 'empty_sparse_hits', 'vendor_hits'):
        (target / 'sglang_penalty133' / name).mkdir(parents=True, exist_ok=True)
    (target / 'baseline/sglang').mkdir(parents=True, exist_ok=True)


def restage_fusion(source: Path, accepted: Path, parent: Path) -> Path:
    report = load(accepted)
    if not accepted.is_relative_to(source) or not report['full4_verified'] or report['engine'] != 'sglang':
        raise ValueError('The staged source must contain the accepted four-tier SGLang run')
    state = load(source / 'assets-state.json')
    if state['phase'] != 'assets_prepared' or not state['datasets_staged']:
        raise ValueError('The source runtime assets have not been verified')
    definition = load(source / 'asset-plan.json')
    fusion = load(source / 'fusion-source-receipt.json')
    if len(fusion['source_files']) != 3 or any(
        definition['files'].get(name) != evidence['replacement_sha256']
        for name, evidence in fusion['source_files'].items()
    ):
        raise ValueError('The source runtime does not contain the accepted donor overlays')
    target = Path(tempfile.mkdtemp(prefix='two-donor-runtime.', dir=parent))
    for relative, digest in definition['files'].items():
        copy_verified(source / relative, target / relative, digest)
    copy_native_assets(source, target)
    argv = load(source / 'fusion-launch-argv.json')
    prepare_runtime_dirs(argv, target)
    for index, item in enumerate(argv):
        if index and argv[index - 1] == '-v':
            host, separator, destination = item.partition(':')
            mount = Path(host)
            if mount.is_relative_to(source):
                replacement = target / mount.relative_to(source)
                if not replacement.exists():
                    raise FileNotFoundError(f'Unstaged runtime mount {mount.relative_to(source)}')
                argv[index] = str(replacement) + separator + destination
        if str(source) in argv[index]:
            raise ValueError('The new launch still refers to the scored runtime')
    for receipt in ('asset-plan.json', 'fusion-source-receipt.json'):
        shutil.copyfile(source / receipt, target / receipt)
    (target / 'fusion-launch-argv.json').write_text(json.dumps(argv, indent=2) + '\n')
    (target / 'ablation-reference.json').write_text(json.dumps({
        'run_id': report['run_id'],
        'accepted_receipt_sha256': checksum(accepted),
        'source_launch_sha256': checksum(source / 'fusion-launch-argv.json'),
    }, indent=2) + '\n')
    return target


def stage(baseline: Path, fusion: Path, recipe: Path, parent: Path) -> Path:
    definition = load(baseline / 'asset-plan.json')
    state = load(baseline / 'assets-state.json')
    if state['phase'] != 'assets_prepared' or not state['datasets_staged']:
        raise ValueError('Use the already staged Foundry measurement runtime')
    measured_source = definition['files']
    fused_source = load(fusion / 'fusion-source-receipt.json')['source_files']
    if len(fused_source) != 3:
        raise ValueError('Expected the three jointly verified source overlays')
    for relative, hashes in fused_source.items():
        if hashes['measured_sha256'] != measured_source[relative]:
            raise ValueError(f'Invalid historical source fingerprint for {relative}')

    target = Path(tempfile.mkdtemp(prefix='two-donor-runtime.', dir=parent))
    for relative, expected in measured_source.items():
        if relative in fused_source:
            expected = fused_source[relative]['replacement_sha256']
            copy_verified(fusion / relative, target / relative, expected)
            definition['files'][relative] = expected
        else:
            copy_verified(baseline / relative, target / relative, expected)
    copy_native_assets(baseline, target)
    (target / 'asset-plan.json').write_text(json.dumps(definition, indent=2) + '\n')

    argv = load(recipe / 'deployment/sglang-docker.json')
    model = Path(state['model'])
    prepare_runtime_dirs(argv, target)
    for index, value in enumerate(argv[1:], start=1):
        if argv[index - 1] == '-v':
            source = value.split(':', 1)[0]
            if source.startswith('<TASK_ROOT>/'):
                if not (target / source.removeprefix('<TASK_ROOT>/')).exists():
                    raise FileNotFoundError(source)
            argv[index] = value.replace('<TASK_ROOT>', str(target), 1).replace('<MODEL_ROOT>', str(model), 1)
    at = argv.index('--entrypoint')
    argv[at:at] = [entry for flag in FLAGS for entry in ('-e', flag)]
    (target / 'fusion-launch-argv.json').write_text(json.dumps(argv, indent=2) + '\n')
    (target / 'fusion-source-receipt.json').write_bytes((fusion / 'fusion-source-receipt.json').read_bytes())
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'fusion', 'recipe', 'parent'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.parent.mkdir(parents=True, exist_ok=True)
    target = stage(args.baseline.resolve(), args.fusion.resolve(), args.recipe.resolve(), args.parent.resolve())
    print(target)


if __name__ == '__main__':
    main()
