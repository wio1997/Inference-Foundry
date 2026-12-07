"""Export a Foundry reference run's accepted metrics and anonymized SQLite timings."""

import argparse
import ast
import hashlib
import json
import math
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path


PROFILES = (32768, 65536, 131072, 262144)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def inspect_phase(root: Path, phase: dict, load_times) -> dict:
    length, name = phase['input_tokens'], phase['phase']
    expected = 16 if name == 'warmup' else 32
    if (phase['successful'], phase['output_tokens'], phase['max_concurrency']) != (expected, 1024, 16):
        raise ValueError(f'Request or output contract differs for {length} {name}')
    if not phase['exact_actual_inputs_match_shared_dataset'] or phase['steady_activity']['observed_activity']:
        raise ValueError(f'Input identity or steady execution is unverified for {length} {name}')

    details = (root / phase['details']).resolve(strict=True)
    if not details.is_relative_to(root):
        raise ValueError('Details are outside the run directory')
    digest = hashlib.sha256()
    intervals = []
    with ExitStack() as resources, details.open('rb') as source:
        databases = {}
        for line in source:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if (row['success'], row['input_tokens'], row['output_tokens']) != (True, length, 1024):
                raise ValueError(f'A retained request failed the contract for {length} {name}')
            db_path = details.parent / 'db_data' / row['db_name']
            if db_path not in databases:
                connection = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
                databases[db_path] = resources.enter_context(closing(connection))
            reference = row['time_points']
            if isinstance(reference, str):
                reference = ast.literal_eval(reference)
            times = load_times(databases[db_path], reference['__db_ref__'])
            intervals.append((times[0], times[1], times[-1]))

    if digest.hexdigest() != phase['details_sha256'] or len(intervals) != expected:
        raise ValueError(f'Retained request rows differ from the accepted phase for {length} {name}')
    start = min(row[0] for row in intervals)
    end = max(row[2] for row in intervals)
    duration = end - start
    actual = phase['SQLite_timestamp_contract']
    if not actual['SQLite_contained_by_CLI_wall'] or not math.isclose(duration, actual['duration_s'], abs_tol=.001):
        raise ValueError(f'Timing window differs from the accepted phase for {length} {name}')
    output_tps = expected * 1024 / duration
    if not math.isclose(output_tps, phase['output_tokens_per_s'], abs_tol=.001):
        raise ValueError(f'Output throughput differs from the retained SQLite timing for {length} {name}')
    events = sorted((time, delta) for first, _, last in intervals for time, delta in ((first, 1), (last, -1)))
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    if active or peak != 16:
        raise ValueError(f'Observed peak concurrency differs for {length} {name}')

    sources = {str(details.relative_to(root)): digest.hexdigest()}
    for source in (details.with_name(details.name.replace('_details.jsonl', '.csv')),
                   details.with_name(details.name.replace('_details.jsonl', '.json')), *databases):
        with source.open('rb') as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                checksum.update(chunk)
        sources[str(source.relative_to(root))] = checksum.hexdigest()
    return {
        'input_tokens': length, 'phase': name, 'valid_requests': expected,
        'output_tokens_per_request': 1024, 'peak_client_concurrency': peak,
        'client_duration_s': duration, 'output_tokens_per_s': output_tps,
        'steady_activity': phase['steady_activity'],
        'source_sha256': sources, 'timestamps_s': [
            {'start': a-start, 'first_token': b-start, 'end': c-start}
            for a, b, c in intervals
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference-tools', type=Path, required=True)
    parser.add_argument('--engine', choices=('sglang', 'vllm'), default='sglang')
    parser.add_argument('--profiles', type=int, nargs='+', choices=PROFILES, default=PROFILES)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_tools.resolve()))
    from analyze_stream_timeline import load_times

    root = args.run.resolve(strict=True)
    report = read_json(root / 'accepted_phases.json')
    expected = {(length, name) for length in args.profiles for name in ('warmup', 'formal')}
    phases = [phase for phase in report['phase_checks'] if phase['input_tokens'] in args.profiles]
    if len(phases) != len(expected) or {(r['input_tokens'], r['phase']) for r in phases} != expected:
        raise ValueError('The requested original phases have yet to complete')
    metrics = [item for item in report['formal_metrics'] if item['input_tokens'] in args.profiles]
    if report['engine'] != args.engine or len(metrics) != len(args.profiles):
        raise ValueError(f'Invalid {args.engine} formal receipt')
    for phase, metric in zip((r for r in phases if r['phase'] == 'formal'), metrics):
        if phase['input_tokens'] != metric['input_tokens'] or not math.isclose(
            phase['output_tokens_per_s'], metric['aggregate_output_tokens_per_s'], abs_tol=.001,
        ):
            raise ValueError('Formal phase and published aggregate disagree')
    print(json.dumps({
        'engine': report['engine'], 'run_id': report['run_id'],
        'full4_verified': report['full4_verified'] and set(args.profiles) == set(PROFILES),
        'timestamp_scope': 'request start, first token and completion relative to phase start',
        'formal_metrics': metrics, 'phases': [inspect_phase(root, phase, load_times) for phase in phases],
    }, indent=2))


if __name__ == '__main__':
    main()
