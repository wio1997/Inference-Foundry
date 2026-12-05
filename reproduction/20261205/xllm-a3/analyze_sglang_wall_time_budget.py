"""Recompute the improvement required by the SGLang throughput target."""

import argparse
import json
import math
from pathlib import Path

from export_xllm_formal_timeline import client_windows


def summarize(phase, metric, multiplier):
    length = phase['input_tokens']
    if length != metric['input_tokens'] or len(phase['timestamps_s']) != 32:
        raise ValueError(f'Expected the 32 retained formal requests for {length}')
    if phase['peak_client_concurrency'] != 16 or phase['output_tokens_per_request'] != 1024:
        raise ValueError(f'Workload contract differs at {length}')
    if phase['steady_activity']['observed_activity']:
        raise ValueError(f'Unexpected compilation during the formal {length} phase')

    windows = client_windows(phase['timestamps_s'])['nonoverlapping_wall_seconds']
    wall = sum(windows.values())
    if not math.isclose(wall, metric['duration_s'], abs_tol=0.001):
        raise ValueError(f'Retained wall time differs from the accepted {length} result')
    tokens = len(phase['timestamps_s']) * phase['output_tokens_per_request']
    baseline = tokens / wall
    if not math.isclose(baseline, metric['aggregate_output_tokens_per_s'], abs_tol=0.001):
        raise ValueError(f'Retained throughput differs from the accepted {length} result')

    target_wall = wall / multiplier
    mixed = windows['waiting_and_streaming']
    return {
        'input_tokens': length,
        'output_tokens': tokens,
        'baseline_tps': baseline,
        'client_windows_s': windows,
        'baseline_wall_s': wall,
        'minimum_target_tps': baseline * multiplier,
        'maximum_target_wall_s': target_wall,
        'minimum_wall_time_to_save_s': wall - target_wall,
        'minimum_mixed_window_savings_if_all_other_windows_removed_s': max(0.0, mixed - target_wall),
        'remaining_wall_if_streaming_only_window_were_removed_s': wall - windows['streaming_only'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--multiplier', type=float, default=1.5)
    args = parser.parse_args()
    if not math.isfinite(args.multiplier) or args.multiplier <= 1:
        parser.error('--multiplier must be a finite number greater than one')

    original = json.loads(args.receipt.read_bytes())
    if original['engine'] != 'sglang' or not original['full4_verified']:
        parser.error('Expected an audited four-tier SGLang baseline')
    metrics = {item['input_tokens']: item for item in original['formal_metrics']}
    rows = [summarize(phase, metrics[phase['input_tokens']], args.multiplier)
            for phase in original['phases'] if phase['phase'] == 'formal']
    if {row['input_tokens'] for row in rows} != {32768, 65536, 131072, 262144} or len(rows) != 4:
        parser.error('One formal result per input tier is required')
    print(json.dumps({
        'source': args.receipt.name,
        'run_id': original['run_id'],
        'multiplier': args.multiplier,
        'scope': 'Client wall-clock arithmetic on the current standalone SGLang evidence. '
                 'The best-of-three denominator can raise the target. '
                 'Window deletion is a counterfactual that holds the other windows fixed.',
        'profiles': rows,
    }, indent=2))


if __name__ == '__main__':
    main()
