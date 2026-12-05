"""Export an accepted xLLM phase's request-time evidence without prompts."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from export_sglang_receipt import PROFILES, inspect_phase


def client_windows(intervals: list[dict]) -> dict:
    events = defaultdict(lambda: [0, 0])
    for row in intervals:
        events[row['start']][0] += 1
        events[row['first_token']][0] -= 1
        events[row['first_token']][1] += 1
        events[row['end']][1] -= 1
    windows = dict(waiting_only=0.0, streaming_only=0.0, waiting_and_streaming=0.0, idle=0.0)
    waiting = streaming = 0
    previous = min(events)
    for when, (wait_delta, stream_delta) in sorted(events.items()):
        if waiting and streaming:
            name = 'waiting_and_streaming'
        elif waiting:
            name = 'waiting_only'
        elif streaming:
            name = 'streaming_only'
        else:
            name = 'idle'
        windows[name] += when - previous
        waiting += wait_delta
        streaming += stream_delta
        previous = when
    if waiting or streaming:
        raise ValueError('The request timeline did not close')
    first_wave = sorted(intervals, key=lambda row: row['start'])
    ttft = lambda rows: median(row['first_token'] - row['start'] for row in rows)
    last_first = max(row['first_token'] for row in intervals)
    return {
        'nonoverlapping_wall_seconds': windows,
        'first_token_min_s': min(row['first_token'] for row in intervals),
        'last_first_token_s': last_first,
        'last_first_token_to_phase_end_s': max(events) - last_first,
        'first_16_median_ttft_s': ttft(first_wave[:16]),
        'refilled_16_median_ttft_s': ttft(first_wave[16:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('length', type=int, choices=PROFILES)
    parser.add_argument('--reference-tools', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_tools.resolve()))
    from analyze_stream_timeline import load_times

    root = args.run.resolve(strict=True) / 'aisbench'
    validated = json.loads((root / f'formal_{args.length}_validated.json').read_bytes())
    if not validated['steady_activity_passed'] or not validated['xllm_counters']['zero_prefix_hits_with_expected_admissions']:
        raise ValueError('Expected a steady, cold-prefix phase')
    phase = dict(validated['request'], SQLite_timestamp_contract=validated['timing'],
                 steady_activity={'observed_activity': False})
    evidence = inspect_phase(root, phase, load_times)
    timeline = client_windows(evidence['timestamps_s'])
    print(json.dumps({'engine': 'xllm', 'phase': evidence, 'client_windows': timeline}, indent=2))


if __name__ == '__main__':
    main()
