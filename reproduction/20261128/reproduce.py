"""Prepare the 2026-11-28 comparison and emit the measured container launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = HERE.parent / '20261116'
CORE_PREPARE = REPO / 'scripts/current_prepare.py'
NATIVE = 'sha256:ce42d65b2403992ad2e2b06c61f4f048babb57e455cfe307b018345e36c5e98b'
CACHE_ENVS = {
    'TMPDIR', 'HF_HOME', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR',
    'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'PYTHONPYCACHEPREFIX',
    'ASCEND_PROCESS_LOG_PATH', 'ASCEND_WORK_PATH', 'SGLANG_G95_ROUTE_CAPTURE_DIR',
}


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def launch_args(engine, runtime, model, name):
    args = load(HERE / f'deployment/{engine}-docker.json')
    for i, value in enumerate(args):
        previous = args[i - 1] if i else None
        if previous == '--name' and name:
            args[i] = name
        if previous == '-v':
            args[i] = value.replace('<TASK_ROOT>', str(runtime), 1).replace('<MODEL_ROOT>', str(model), 1)
    return args


def stage(engine, runtime, model, no_datasets):
    cmd = [sys.executable, str(CORE_PREPARE), '--stage', '--runtime-root', str(runtime)]
    if no_datasets:
        cmd.append('--skip-datasets')
    subprocess.run(cmd, cwd=REPO, check=True)
    inherited = {r['path']: r['published_sha256'] for r in load(BASE/'runtime-manifest.json')['files']}
    for item in load(HERE/'runtime-delta.json')['files']:
        source = HERE/'runtime'/item['path']
        target = runtime/item['path']
        assert sha(source) == item['published_sha256']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        inherited[item['path']] = item['published_sha256']
    for file in (runtime/'configs').glob('*.py'):
        inherited[str(file.relative_to(runtime))] = sha(file)
    shutil.copyfile(HERE/'dataset-manifest.json', runtime/'datasets/manifest.json')
    launch = launch_args(engine, runtime, model, None)
    for i, value in enumerate(launch):
        if i and launch[i - 1] == '-e':
            key, path = value.split('=', 1)
            if key in CACHE_ENVS and path.startswith('/task/'):
                (runtime/path.removeprefix('/task/')).mkdir(parents=True, exist_ok=True)
    (runtime/'baseline'/engine).mkdir(parents=True)
    if engine == 'sglang':
        for child in ('integration', 'mapping_audit', 'projection_hits', 'smallHC_hits', 'empty_sparse_hits', 'vendor_hits'):
            (runtime/'sglang_penalty133'/child).mkdir(parents=True, exist_ok=True)
    write(runtime/'asset-plan.json', {'files': inherited,'model_controls': load(HERE/'model-control-hashes.json')})
    write(runtime/'assets-state.json', {'phase': 'assets_prepared', 'model': str(model), 'datasets_staged': not no_datasets})


def operator_interfaces():
    q = load(HERE/'component/qli_mode2_build.json')
    m = load(HERE/'component/fuseep_peer_build.json')
    return {q['json_file']: q['stable_interface_fields'],
            **{Path(k).with_suffix('.json').name: v['interface'] for k, v in m['variants'].items()}}


def build(runtime):
    assert (runtime/'asset-plan.json').is_file(), 'Stage a fresh runtime first'
    subprocess.run([sys.executable, str(CORE_PREPARE), '--build', '--runtime-root', str(runtime)],
                   cwd=REPO, check=True)
    build_dir = runtime/'operators-cpu'
    build_dir.mkdir()
    for child in ('tmp','cache'):
        (build_dir/child).mkdir()
    subprocess.run(['docker','run','--rm','--network','none','--runtime','runc','--cpus','6','--memory','9g',
        '--pids-limit','180','-v',f'{build_dir}:/build','-v',f'{HERE}:/publication:ro',
        '-e','TMPDIR=/build/tmp','-e','ASCEND_WORK_PATH=/build/cache','-e','ASCEND_CACHE_PATH=/build/cache',
        '--entrypoint','bash',NATIVE,'/publication/build/build_operators.sh'], cwd=runtime, check=True, timeout=600)
    pins = load(HERE/'replacement-sha256.json')
    interfaces = operator_interfaces()
    receipt = {}
    for rel, expected in sorted(pins.items()):
        dest = runtime/rel
        op = dest.parent.name
        source = build_dir/op/'out'/dest.name
        if dest.suffix == '.json':
            info = load(source)
            assert all(info[k] == v for k, v in interfaces[dest.name].items()), dest.name
        if dest.is_symlink():
            dest.unlink()
        shutil.copyfile(source, dest)
        receipt[rel] = {'measured_sha256': expected, 'rebuilt_sha256': sha(dest)}
    write(runtime/'operator-build-hashes.json', receipt)


def check_files(engine, runtime, model, args):
    plan = load(runtime/'asset-plan.json')
    assert load(runtime/'assets-state.json') == {'phase': 'assets_prepared', 'model': str(model), 'datasets_staged': True}
    for name, expected in plan['model_controls'].items():
        assert sha(model/name) == expected, name
    for name, expected in plan['files'].items():
        assert sha(runtime/name) == expected, name
    for item in load(HERE/'dataset-manifest.json')['profiles']:
        name = item['path'].removeprefix('/task/')
        assert sha(runtime/name) == item['sha256'], name
    if engine == 'sglang':
        assert not any((runtime/'sglang_penalty133'/group/'FROZEN.json').exists()
                       for group in ('projection_hits','smallHC_hits'))
        modified = load(runtime/'operator-build-hashes.json')
        replacement = load(HERE/'replacement-sha256.json')
        assert set(modified) == set(replacement)
        for path, item in modified.items():
            assert item['measured_sha256'] == replacement[path] and sha(runtime/path) == item['rebuilt_sha256'], path
        for item in load(runtime/'rebuilt-binary-hashes.json'):
            if item['path'] not in replacement:
                assert sha(runtime/item['path']) == item['rebuilt_sha256'], item['path']
    for i, value in enumerate(args):
        if i and args[i-1] == '-v':
            assert Path(value.split(':',1)[0]).exists(), value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage','build','command'))
    parser.add_argument('--engine', choices=('sglang','vllm'), required=True)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--skip-datasets', action='store_true')
    parser.add_argument('--check-files', action='store_true')
    parser.add_argument('--name')
    args = parser.parse_args()
    root, model = args.runtime_root.resolve(), args.model_path.resolve()
    if args.action == 'stage':
        stage(args.engine, root, model, args.skip_datasets)
    elif args.action == 'build':
        assert args.engine == 'sglang', 'vLLM uses the pinned donor image without an overlay build'
        build(root)
    else:
        argv = launch_args(args.engine, root, model, args.name)
        if args.check_files:
            check_files(args.engine, root, model, argv)
        print(shlex.join(argv))


if __name__=='__main__':
    main()
