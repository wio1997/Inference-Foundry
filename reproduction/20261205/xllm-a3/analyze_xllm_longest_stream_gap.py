#!/usr/bin/env python3
"""Test whether removing one observed client-wide output gap could match a reference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

from analyze_xllm_completion_window import read_qualified_streams


def analyze(validated_path, client_path, reference_path, stream_reader):
    validated = json.loads(validated_path.read_bytes())
    request, metrics = (validated[key] for key in ('request', 'aisbench'))
    client = json.loads(client_path.read_bytes())['phase']
    reference_record = json.loads(reference_path.read_bytes())
    reference, = reference_record['formal_metrics']
    length = request['input_tokens']
    for measured in (metrics, reference):
        assert (measured['input_tokens'], measured['output_tokens'],
                measured['successful_requests'], measured['configured_concurrency']) == (length, 1024, 32, 16)
    assert request['phase'] == client['phase'] == 'formal'
    assert validated['steady_activity_passed']
    assert validated['xllm_counters']['zero_prefix_hits_with_expected_admissions']
    assert reference_record['engine'] == 'vllm'
    assert (client['valid_requests'], client['peak_client_concurrency'],
            client['output_tokens_per_request']) == (32, 16, 1024)

    load_times = runpy.run_path(str(stream_reader))['load_times']
    digest, streams = read_qualified_streams(validated_path.parent, request, client, load_times)
    origin = min(times[0] for times in streams)
    wall = max(times[-1] for times in streams) - origin
    assert math.isclose(wall, metrics['duration_s'], rel_tol=0, abs_tol=0.001)
    assert math.isclose(wall, client['client_duration_s'], rel_tol=0, abs_tol=0.001)
    frames = sorted(stamp for times in streams for stamp in times[1:-1])
    begin, end = max(
        ((begin, end) for begin, end in zip(frames, frames[1:])
         if any(times[1] <= begin < end <= times[-1] for times in streams)),
        key=lambda pair: pair[1] - pair[0],
    )
    gap = end - begin
    output_tokens = metrics['successful_requests'] * metrics['output_tokens']
    target_wall = reference['duration_s']
    remaining_wall = wall - gap
    return {
        'input_tokens': length,
        'database_sha256': digest,
        'qualification_sha256': hashlib.sha256(validated_path.read_bytes()).hexdigest(),
        'reference_run': reference_record['run_id'],
        'reference_receipt_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'output_tokens': output_tokens,
        'observed_wall_s': wall,
        'observed_output_tps': output_tokens / wall,
        'reference_wall_s': target_wall,
        'reference_output_tps': output_tokens / target_wall,
        'longest_global_gap_relative_s': [begin - origin, end - origin],
        'gap_s': gap,
        'clients_streaming_at_gap_start': sum(times[1] <= begin < times[-1] for times in streams),
        'clients_waiting_for_first_frame_at_gap_start': sum(times[0] <= begin < times[1] for times in streams),
        'clients_starting_during_gap': sum(begin < times[0] < end for times in streams),
        'output_tps_with_gap_removed': output_tokens / remaining_wall,
        'wall_savings_required_to_match_reference': max(0.0, wall - target_wall),
        'wall_remaining_to_save_if_gap_removed_s': max(0.0, remaining_wall - target_wall),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('validated', 'client', 'reference', 'stream_reader'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.validated, args.client, args.reference, args.stream_reader), indent=2))


if __name__ == '__main__':
    main()
