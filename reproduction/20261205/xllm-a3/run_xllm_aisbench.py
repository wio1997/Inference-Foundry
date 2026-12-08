"""Run the pinned AISBench protocol against a smoke-verified TASK-18 service."""

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path


CLIENT = 'sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76'
PROFILES = (32768, 65536, 131072, 262144)
PROMPT_COUNTER = 'prefix_cache_prompt_tokens_total'
HIT_COUNTER = 'prefix_cache_hit_tokens_total'
XLLM_COUNTERS = (
    PROMPT_COUNTER,
    HIT_COUNTER,
    'num_concurrent_requests',
    'server_request_total_limit',
    'scheduling_latency_seconds',
    'speculative_num_drafts_total',
    'speculative_num_accepted_tokens_total',
    'speculative_num_draft_tokens_total',
    'speculative_execution_latency_seconds_draft',
    'speculative_execution_latency_seconds_target',
    'speculative_execution_latency_seconds_validation',
)


def read_xllm_counters() -> dict[str, str]:
    # The API process admits requests for all DP groups. Worker timing is retained
    # with the rank-0 process scope, where it may cover only a subset of ranks.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = 'http://127.0.0.1:18518/vars/' + ','.join(XLLM_COUNTERS) + '?console=1'
    try:
        with opener.open(url, timeout=5) as response:
            lines = response.read().decode().splitlines()
    except (OSError, UnicodeError):
        return {}

    readings = {}
    for line in lines:
        name, _, raw = line.partition(':')
        name, raw = name.strip(), raw.strip()
        if name not in XLLM_COUNTERS:
            continue
        try:
            number = Decimal(raw)
        except InvalidOperation:
            continue
        if number.is_finite() and number >= 0:
            readings[name] = raw
    return readings


def xllm_counter_evidence(before: dict[str, str], after: dict[str, str], expected_prompt_tokens: int) -> dict:
    delta = {name: Decimal(after[name]) - Decimal(before[name]) for name in before.keys() & after.keys()}
    verified_cold = False
    rounding_allowance = Decimal(0)
    if PROMPT_COUNTER in delta and HIT_COUNTER in delta:
        # bRPC may print large double counters in rounded scientific notation.
        for snapshot in (before, after):
            exponent = Decimal(snapshot[PROMPT_COUNTER]).as_tuple().exponent
            if exponent > 0:
                rounding_allowance += Decimal(10) ** exponent / 2
        verified_cold = delta[HIT_COUNTER] == 0 and (
            abs(delta[PROMPT_COUNTER] - expected_prompt_tokens) <= rounding_allowance
        )
    return {
        'scope': 'xLLM rank-0 process counters at the benchmark phase boundaries',
        'before': before,
        'after': after,
        'delta': {name: str(value) for name, value in sorted(delta.items())},
        'expected_prompt_tokens': expected_prompt_tokens,
        'prompt_counter_rounding_allowance': str(rounding_allowance),
        'zero_prefix_hits_with_expected_admissions': verified_cold,
    }


def docker_inspect(container: str) -> dict:
    return json.loads(subprocess.check_output(['docker', 'inspect', container], timeout=15))[0]


def verify_service(container_id: str, out: Path, tag: str) -> None:
    server = docker_inspect(container_id)
    if not server['State']['Running'] or server['Config']['Labels'].get('task') != 'TASK-18':
        raise RuntimeError('The task-owned inference service has exited or been replaced')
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


def retain_compile_affected_phase(out: Path, tag: str, attempt: int, boundary_offset: int) -> None:
    retained = out / 'compile_flagged_attempts' / f'{tag}_try{attempt}'
    retained.mkdir(parents=True)
    for name in (tag, f'{tag}_command.json', f'{tag}_cli.log', f'{tag}_validated.json'):
        (out / name).rename(retained / name)
    shutil.copyfile(out / 'clock_anchor.json', retained / 'clock_anchor.json')
    with (out / 'phase_boundaries.jsonl').open('rb+') as boundaries:
        boundaries.seek(boundary_offset)
        (retained / 'phase_boundaries.jsonl').write_bytes(boundaries.read())
        boundaries.truncate(boundary_offset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--profiles', type=int, nargs='+', choices=PROFILES, default=PROFILES)
    parser.add_argument('--reference-tools', type=Path, required=True)
    parser.add_argument('--engine', choices=('xllm', 'deepinfer'), default='xllm')
    parser.add_argument('--deepinfer-revision', choices=('pr267', 'pr285'))
    parser.add_argument('--campaign-seconds', type=int, default=3600)
    parser.add_argument('--phase-seconds', type=int, default=1200)
    parser.add_argument('--warmup-only', action='store_true', help='Run one cold xLLM PR3011 warmup to collect compile artifacts')
    args = parser.parse_args()
    if min(args.campaign_seconds, args.phase_seconds) <= 0:
        parser.error('Campaign and phase durations must be positive')
    if args.deepinfer_revision is not None and args.engine != 'deepinfer':
        parser.error('--deepinfer-revision requires --engine deepinfer')
    if args.warmup_only and (args.engine != 'xllm' or len(args.profiles) != 1):
        parser.error('--warmup-only requires xLLM and exactly one input length')
    sys.path.insert(0, str(args.reference_tools.resolve()))
    from analyze_aisbench_results import analyze
    from steady_activity import COMPILE_LINE
    from validate_requests import validate_request_phase
    from verify_timestamps import verify_phase

    root = args.task_root.resolve()
    run = args.run.resolve()
    if not (run / 'smoke-passed').is_file():
        raise RuntimeError('The model has yet to pass the 16-token generation check')
    if not (root / 'log' / 'data-contract.exit').is_file() or (root / 'log' / 'data-contract.exit').read_text().strip() != '0':
        raise RuntimeError('The 128-token prefixes have not been checked against the shared prompts')
    container_id = (run / 'container.id').read_text().strip()
    out = run / 'aisbench'
    out.mkdir(exist_ok=False)
    server = docker_inspect(container_id)
    server_env = dict(item.split('=', 1) for item in (server['Config'].get('Env') or []) if '=' in item)
    model_index = args.model / 'quant_model_weights.safetensors.index.json'
    scope = {
        'engine': args.engine,
        'image_id': server['Image'],
        'client_image_id': CLIENT,
        'host_id': hashlib.sha256(f'TASK-18:{socket.gethostname()}'.encode()).hexdigest(),
        'model_index_sha256': hashlib.sha256(model_index.read_bytes()).hexdigest() if model_index.is_file() else None,
    }
    if args.engine == 'xllm':
        scope['runtime_profile'] = server_env.get('XLLM_RUNTIME_PROFILE', 'pr2844')
        if 'XLLM_MAX_CACHE_SIZE' in server_env:
            scope['kv_cache_budget_bytes'] = int(server_env['XLLM_MAX_CACHE_SIZE'])
        if server_env.get('XLLM_PR3011_MOE_BACKEND') == 'mc2':
            scope['pr3011_mc2_rank_launcher_sha256'] = (run / 'mc2-rank-launcher.sha256').read_text().strip()
            model_overlay = run / 'mc2-prefill-model.sha256'
            if model_overlay.is_file():
                scope['pr3011_mc2_prefill_model_sha256'] = model_overlay.read_text().strip()
        if args.warmup_only:
            if scope['runtime_profile'] != 'pr3011':
                raise RuntimeError('Compile artifact collection requires the PR3011 engine')
            scope['warmup_only'] = True
            scope['diagnostic_only'] = True
        mega_moe_overlay = run / 'mega-moe-eager-overlay.sha256'
        if mega_moe_overlay.is_file():
            scope['pr3011_mega_moe_eager_overlay_sha256'] = mega_moe_overlay.read_text().strip()
        package_location = server_env.get('XLLM_PACKAGE_DIR')
        if scope['runtime_profile'] in ('current', 'pr3011') and package_location:
            package = Path(package_location).resolve()
            if package.is_relative_to(root):
                model_sources = package / 'xllm/python/models'
                scope['python_model_sha256'] = {
                    name: hashlib.sha256((model_sources / name).read_bytes()).hexdigest()
                    for name in ('deepseek_v4.py', 'deepseek_v41.py') if (model_sources / name).is_file()
                }
                moe_source = package / 'xllm/python/kernels_npu/moe.py'
                if moe_source.is_file():
                    scope['python_moe_provider_sha256'] = hashlib.sha256(moe_source.read_bytes()).hexdigest()
        draft_receipt = run / 'draft-verification.json'
        if scope['runtime_profile'] == 'pr3011' and not draft_receipt.is_file():
            raise RuntimeError('The PR3011 smoke test has yet to verify DSpark graph replay')
        if draft_receipt.is_file():
            draft = json.loads(draft_receipt.read_bytes())
            scope['smoke_draft_verification'] = {key: draft[key] for key in (
                'verified_rounds', 'proposed_tokens', 'accepted_tokens', 'target_graph_replay_ranks',
            )}
            if scope['runtime_profile'] == 'pr3011':
                scope['package_manifest_sha256'] = (run / 'package-manifest.sha256').read_text().split()[0]
                scope['smoke_draft_verification']['draft_graph_replay_ranks'] = draft['draft_graph_replay_ranks']
    else:
        scope['deepinfer_revision'] = args.deepinfer_revision
        if 'TASK18_DEEPINFER_PHASE_SECONDS' in server_env:
            scope['server_request_timeout_seconds'] = int(server_env['TASK18_DEEPINFER_PHASE_SECONDS'])
        if 'DEEPINFER_TASK18_PREFILL_VARIANT' in server_env:
            scope['prefill_variant'] = server_env['DEEPINFER_TASK18_PREFILL_VARIANT']
            scope['prefill_source_sha256'] = (run / 'prefill-overlay.sha256').read_text().split()[0]
        if server_env.get('DEEPINFER_TASK18_FORWARD_MODE') == '1':
            scope['diagnostic_only'] = True
            scope['forward_mode_source_sha256'] = (run / 'forward-mode-overlay.sha256').read_text().split()[0]
        yoco_mode = server_env.get('DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE', 'off')
        if yoco_mode != 'off':
            scope['diagnostic_only'] = True
            scope['yoco_prefill_truncation_mode'] = yoco_mode
            scope['yoco_prefill_keep_tokens'] = int(server_env['DEEPINFER_YOCO_PREFILL_KEEP_TOKENS'])
    (out / 'measurement_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
    if args.deepinfer_revision == 'pr285':
        (out / 'scope.txt').write_text('PR 285 native DeepInfer, W8A8, CP4×DP4, EP16. '
                                      'Fixed four proposals and target and draft graphs requested. '
                                      'See service startup and request receipts for actual dispatch.\n')
    elif args.engine == 'deepinfer':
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
        '-e', 'TMPDIR=/task/out/client-tmp', '--entrypoint', 'sleep', CLIENT, str(args.campaign_seconds + 60),
    ], check=True, timeout=30)

    def boundary(stage: str, phase: str, length: int) -> None:
        with (out / 'phase_boundaries.jsonl').open('a') as stream:
            print(json.dumps({'stage': stage, 'phase': phase, 'input_tokens': length,
                              'wall_epoch_seconds': time.time()}), file=stream)

    try:
        with (run / 'benchmark.pid').open('x') as stream:
            print(os.getpid(), file=stream)
        deadline = time.monotonic() + args.campaign_seconds
        compile_affected = []
        cold_unverified = []
        phases = [('warmup', 16)]
        if not args.warmup_only:
            phases.append(('formal', 32))
        retry_compile = not args.warmup_only and scope.get('runtime_profile') in ('current', 'pr3011')
        max_attempts = 2 if retry_compile else 1
        for length in args.profiles:
            for phase, count in phases:
                tag = f'{phase}_{length}'
                for attempt in range(1, max_attempts + 1):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('The configured campaign window has ended')
                    verify_service(container_id, out, f'{tag}_before')
                    cmd = ['docker', 'exec', client, 'timeout', '--signal=TERM', '--kill-after=30', str(args.phase_seconds),
                           'ais_bench', f'/task/configs/aisbench_{args.engine}_{tag}.py', '--mode', 'perf',
                           '--num-warmups', '0', '--num-prompts', str(count), '--max-num-workers', '1',
                           '--work-dir', f'/task/out/{tag}']
                    (out / f'{tag}_command.json').write_text(json.dumps(cmd))
                    compiled_before = compile_files(run)
                    if args.deepinfer_revision == 'pr285':
                        rank_logs = [run / 'engine.log']
                    elif args.engine == 'xllm':
                        rank_logs = list(run.glob('rank-*.log'))
                    else:
                        rank_logs = list((run / 'torchrun').glob('*/*/*/stderr.log'))
                    log_offsets = {path: path.stat().st_size for path in rank_logs}
                    counters_before = read_xllm_counters() if args.engine == 'xllm' else {}
                    boundaries = out / 'phase_boundaries.jsonl'
                    boundary_offset = boundaries.stat().st_size if boundaries.exists() else 0
                    boundary('before_CLI', phase, length)
                    try:
                        phase_deadline = time.monotonic() + args.phase_seconds + 40
                        run_deadline = min(deadline, phase_deadline)
                        run_phase(cmd, out / f'{tag}_cli.log', run_deadline, container_id, tag)
                    except subprocess.CalledProcessError as error:
                        (out / f'{tag}_failure.json').write_text(json.dumps({
                            'phase': phase, 'input_tokens': length, 'exit_code': error.returncode,
                            'phase_limit_seconds': args.phase_seconds,
                        }, indent=2) + '\n')
                        raise
                    except TimeoutError:
                        (out / f'{tag}_failure.json').write_text(json.dumps({
                            'phase': phase, 'input_tokens': length,
                            'deadline': 'campaign' if deadline <= phase_deadline else 'host_phase',
                            'phase_limit_seconds': args.phase_seconds,
                            'campaign_limit_seconds': args.campaign_seconds,
                        }, indent=2) + '\n')
                        raise
                    finally:
                        boundary('after_CLI', phase, length)
                    counters_after = read_xllm_counters() if args.engine == 'xllm' else {}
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
                    verified_cold = True
                    if args.engine == 'xllm':
                        evidence = xllm_counter_evidence(counters_before, counters_after, length * count)
                        validation['xllm_counters'] = evidence
                        verified_cold = evidence['zero_prefix_hits_with_expected_admissions']
                    if phase == 'formal':
                        validation['aisbench'] = analyze(out, length)
                    (out / f'{tag}_validated.json').write_text(json.dumps(validation, indent=2) + '\n')
                    if not validation['steady_activity_passed'] and verified_cold and attempt < max_attempts:
                        retain_compile_affected_phase(out, tag, attempt, boundary_offset)
                        print(f'{tag}: compile-affected attempt {attempt} retained; retrying the same frozen input', flush=True)
                        continue
                    if not validation['steady_activity_passed']:
                        compile_affected.append(tag)
                    if not verified_cold:
                        cold_unverified.append(tag)
                    status = 'steady activity passed' if validation['steady_activity_passed'] else 'compilation detected'
                    if args.engine == 'xllm':
                        status += ', cold prefix verified' if tag not in cold_unverified else ', cold prefix unverified'
                    print(f'{tag}: request data and timing passed, {status}', flush=True)
                    break
        if compile_affected and not args.warmup_only:
            raise RuntimeError('Phases with compilation excluded from steady-state scoring: ' + ', '.join(compile_affected))
        if cold_unverified:
            raise RuntimeError('Phases without verified cold-prefix admissions: ' + ', '.join(cold_unverified))
    finally:
        try:
            if docker_inspect(client)['Config']['Labels'].get('task') == 'TASK-18':
                subprocess.run(['docker', 'rm', '-f', client], check=True, timeout=35)
        finally:
            (run / 'benchmark.pid').unlink(missing_ok=True)
            (run / 'stop').touch()


if __name__ == '__main__':
    main()
