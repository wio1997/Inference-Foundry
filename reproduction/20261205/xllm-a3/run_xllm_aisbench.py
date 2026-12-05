"""Run the pinned AISBench protocol against a smoke-verified TASK-18 service."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


CLIENT = 'sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76'
PROFILES = (32768, 65536, 131072, 262144)


def docker_inspect(container: str) -> dict:
    return json.loads(subprocess.check_output(['docker', 'inspect', container], timeout=15))[0]


def verify_service(container_id: str, out: Path, tag: str) -> None:
    server = docker_inspect(container_id)
    if not server['State']['Running'] or server['Config']['Labels'].get('task') != 'TASK-18':
        raise RuntimeError('The task-owned xLLM service has exited or been replaced')
    sample = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=25)
    own, foreign = set(), set()
    for row in sample.splitlines():
        fields = [field.strip() for field in row.split('|')[1:-1]]
        if len(fields) < 4 or not re.fullmatch(r'\d+\s+\d+', fields[0]) or not fields[1].isdigit():
            continue
        pid = int(fields[1])
        try:
            cgroup = Path(f'/proc/{pid}/cgroup').read_text()
        except FileNotFoundError:
            continue
        (own if server['Id'] in cgroup else foreign).add(pid)
    with (out / 'ownership.jsonl').open('a') as stream:
        print(json.dumps({'phase': tag, 'task_pids': len(own), 'foreign_processes': len(foreign)}), file=stream)
    if len(own) < 16 or foreign:
        raise RuntimeError('Physical-device ownership differs from the 16-rank scoring layout')


def compile_files(run: Path) -> dict[str, tuple[int, int]]:
    files = {}
    for cache in (run / 'cache', run / 'triton'):
        for path in cache.rglob('*'):
            if not path.is_file() or path.is_symlink() or path.suffix == '.lock':
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            files[str(path.relative_to(run))] = (stat.st_size, stat.st_mtime_ns)
    return files


def run_phase(cmd: list[str], log_path: Path, deadline: float, container_id: str, tag: str) -> None:
    with log_path.open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'Benchmark phase {tag} exceeded its deadline')
                try:
                    status = process.wait(timeout=min(remaining, 30))
                except subprocess.TimeoutExpired:
                    verify_service(container_id, log_path.parent, f'{tag}_during')
                    continue
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
                return
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--profiles', type=int, nargs='+', choices=PROFILES, default=PROFILES)
    parser.add_argument('--reference-tools', type=Path, required=True)
    parser.add_argument('--engine', choices=('xllm', 'deepinfer'), default='xllm')
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_tools.resolve()))
    from analyze_aisbench_results import analyze
    from steady_activity import COMPILE_LINE
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    root = Path(__file__).resolve().parent
    run = args.run.resolve()
    if not (run / 'smoke-passed').is_file():
        raise RuntimeError('The model has yet to pass the 16-token generation check')
    if not (root / 'log' / 'data-contract.exit').is_file() or (root / 'log' / 'data-contract.exit').read_text().strip() != '0':
        raise RuntimeError('The 128-token prefixes have not been checked against the shared prompts')
    container_id = (run / 'container.id').read_text().strip()
    out = run / 'aisbench'
    out.mkdir(exist_ok=False)
    if args.engine == 'deepinfer':
        (out / 'scope.txt').write_text('PR 267 native DeepInfer, CP4×DP4, EP16, with MTP and ACLGraph unavailable. '
                                      'Diagnostic data pending equivalent-option validation.\n')
    (out / 'client-tmp').mkdir()
    model = args.model.resolve()
    client = f'task18-aisbench-{run.name}'
    data_root = out / 'input-identity'
    data_root.mkdir()
    (data_root / 'datasets').symlink_to(root / 'datasets-verified', target_is_directory=True)
    verify_service(container_id, out, 'initial')
    arch = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Architecture}}', CLIENT], text=True).strip()
    if arch != 'arm64':
        raise RuntimeError('The exact Foundry AArch64 AISBench image is not available')
    (out / 'clock_anchor.json').write_text(json.dumps({'wall_epoch_seconds': time.time(), 'monotonic_seconds': time.monotonic()}))
    subprocess.run([
        'docker', 'run', '-d', '--runtime', 'runc', '--name', client, '--label', 'task=TASK-18',
        '--network', 'host', '--cpus', '8', '--memory', '32g', '--security-opt', 'seccomp=unconfined',
        '-v', f'{out}:/task/out', '-v', f'{model}:/task/tokenizer:ro',
        '-v', f'{root / "datasets-verified"}:/task/datasets:ro',
        '-v', f'{root / f"aisbench-{args.engine}-configs"}:/task/configs:ro',
        '-e', 'TMPDIR=/task/out/client-tmp', '--entrypoint', 'sleep', CLIENT, '9000',
    ], check=True, timeout=30)

    def boundary(stage: str, phase: str, length: int) -> None:
        with (out / 'phase_boundaries.jsonl').open('a') as stream:
            print(json.dumps({'stage': stage, 'phase': phase, 'input_tokens': length,
                              'wall_epoch_seconds': time.time()}), file=stream)

    try:
        with (run / 'benchmark.pid').open('x') as stream:
            print(os.getpid(), file=stream)
        deadline = time.monotonic() + 3600
        compile_affected = []
        for length in args.profiles:
            for phase, count in (('warmup', 16), ('formal', 32)):
                if time.monotonic() >= deadline:
                    raise TimeoutError('The Foundry-style one-hour campaign window has ended')
                tag = f'{phase}_{length}'
                verify_service(container_id, out, f'{tag}_before')
                cmd = ['docker', 'exec', client, 'timeout', '--signal=TERM', '--kill-after=30', '1200',
                       'ais_bench', f'/task/configs/aisbench_{args.engine}_{tag}.py', '--mode', 'perf',
                       '--num-warmups', '0', '--num-prompts', str(count), '--max-num-workers', '1',
                       '--work-dir', f'/task/out/{tag}']
                (out / f'{tag}_command.json').write_text(json.dumps(cmd))
                compiled_before = compile_files(run)
                rank_logs = list(run.glob('rank-*.log')) if args.engine == 'xllm' else list(
                    (run / 'torchrun').glob('*/*/*/stderr.log')
                )
                log_offsets = {path: path.stat().st_size for path in rank_logs}
                boundary('before_CLI', phase, length)
                try:
                    run_phase(cmd, out / f'{tag}_cli.log', min(deadline, time.monotonic() + 1240), container_id, tag)
                finally:
                    boundary('after_CLI', phase, length)
                verify_service(container_id, out, f'{tag}_after')
                compiled_after = compile_files(run)
                detail, = (out / tag).rglob('*_details.jsonl')
                request = validate_request_phase(data_root, out, detail, phase, length, count)
                timing = verify_phase(args.reference_tools, out, detail, phase, length)
                validation = {'request': request, 'timing': timing,
                              'detail_sha256': hashlib.sha256(detail.read_bytes()).hexdigest()}
                validation['changed_compile_artifacts'] = sorted(
                    path for path in compiled_before.keys() | compiled_after.keys()
                    if compiled_before.get(path) != compiled_after.get(path)
                )
                markers = []
                for path, offset in log_offsets.items():
                    with path.open('rb') as stream:
                        stream.seek(offset)
                        markers.extend(line for line in stream.read().decode(errors='replace').splitlines()
                                       if COMPILE_LINE.search(line))
                validation['compile_markers'] = markers
                validation['steady_activity_passed'] = not (markers or validation['changed_compile_artifacts'])
                if not validation['steady_activity_passed']:
                    compile_affected.append(tag)
                if phase == 'formal':
                    validation['aisbench'] = analyze(out, length)
                (out / f'{tag}_validated.json').write_text(json.dumps(validation, indent=2) + '\n')
                status = 'steady activity passed' if validation['steady_activity_passed'] else 'compilation detected'
                print(f'{tag}: request data and timing passed, {status}', flush=True)
        if compile_affected:
            raise RuntimeError('Phases with compilation excluded from steady-state scoring: ' + ', '.join(compile_affected))
    finally:
        try:
            if docker_inspect(client)['Config']['Labels'].get('task') == 'TASK-18':
                subprocess.run(['docker', 'rm', '-f', client], check=True, timeout=35)
        finally:
            (run / 'benchmark.pid').unlink(missing_ok=True)
            (run / 'stop').touch()


if __name__ == '__main__':
    main()
