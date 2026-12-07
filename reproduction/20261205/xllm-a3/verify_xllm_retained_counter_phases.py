"""Reconcile retained AISBench phases with independently timed bRPC samples."""

import argparse
import json
from pathlib import Path

from run_xllm_aisbench import PROFILES, XLLM_COUNTERS, xllm_counter_evidence


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def phase_key(event: dict) -> tuple[str, int, str]:
    return event['phase'], event['input_tokens'], event['stage']


def read_warmup_followup(path: Path) -> dict:
    counters = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(':')
        if key.strip() in XLLM_COUNTERS:
            counters[key.strip()] = value.strip()
    captured = path.stat().st_mtime
    return {'observation_started_at': captured, 'observation_finished_at': captured, 'counters': counters}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    evidence = args.run.resolve() / 'aisbench'
    boundaries = read_lines(evidence / 'phase_boundaries.jsonl')
    boundary_times = {phase_key(event): event['wall_epoch_seconds'] for event in boundaries}
    primary = evidence / 'bRPC-counters-console.jsonl'
    samples = {phase_key(row['phase_boundary']): row for row in read_lines(primary) if 'phase_boundary' in row}
    results = []
    for length in PROFILES:
        phase = evidence / f'formal_{length}_validated.json'
        if not phase.is_file():
            continue
        row = json.loads(phase.read_bytes())
        timing, request = row['timing'], row['request']
        start = boundary_times[('formal', length, 'before_CLI')]
        end = boundary_times[('formal', length, 'after_CLI')]
        next_start = min((time for time in boundary_times.values() if time > end), default=float('inf'))
        before = samples.get(('formal', length, 'before_CLI'))
        after = samples.get(('formal', length, 'after_CLI'))
        if before is None and length == 32768:
            followup = evidence / 'warmup_32768_live_gauges.txt'
            if followup.is_file():
                before = read_warmup_followup(followup)

        proof = None
        if before and after:
            within_boundaries = (
                start <= before['observation_started_at'] <= before['observation_finished_at']
                <= timing['SQLite_first_request_wall']
                and end <= after['observation_started_at'] <= after['observation_finished_at'] <= next_start
            )
            if within_boundaries:
                proof = xllm_counter_evidence(before['counters'], after['counters'], length * 32)
        passed = bool(proof and proof['zero_prefix_hits_with_expected_admissions'] and row['steady_activity_passed']
                      and request['successful'] == 32 and request['output_tokens'] == 1024
                      and request['exact_actual_inputs_match_shared_dataset']
                      and timing['SQLite_contained_by_CLI_wall'] and timing['observed_peak_concurrency'] == 16)
        result = {'input_tokens': length, 'eligible': passed, 'steady_activity_passed': row['steady_activity_passed'],
                  'counter_proof': proof, 'original_details_sha256': row['detail_sha256']}
        if passed:
            result['aisbench'] = row['aisbench']
        results.append(result)
    output = {'formal_phases': results, 'full_four_tiers_eligible': len(results) == 4 and all(row['eligible'] for row in results)}
    target = evidence / 'reconciled_formal_phases.json'
    temporary = target.with_suffix('.next')
    temporary.write_text(json.dumps(output, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps(output))


if __name__ == '__main__':
    main()
