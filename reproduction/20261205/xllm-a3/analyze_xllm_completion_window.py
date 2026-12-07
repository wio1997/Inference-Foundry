#!/usr/bin/env python3
"""Read server completion statistics for one validated xLLM phase."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import runpy
import sqlite3
from statistics import mean, median
from zoneinfo import ZoneInfo


COMPLETION = re.compile(
    r'^I(?P<stamp>\d{8} \S+) +\d+ request\.cpp:\d+\] .+?'
    r'request_id: (?P<id>\S+), sequence 0, max_tokens: (?P<max>\d+), .+?'
    r'finish_reason: length, prompt_tokens: (?P<input>\d+), num_prefix_cache_tokens: (?P<hits>\d+), '
    r'generated_tokens: (?P<output>\d+), ttft: (?P<ttft>[\d.]+)ms, '
    r'total_latency: (?P<total>[\d.]+)ms, avg tpot: (?P<tpot>[\d.]+)ms, '
    r'generation speed: [\d.]+ tokens/s, speculative_accepted_tokens: (?P<accepted>\d+), '
    r'speculative_proposed_tokens: (?P<proposed>\d+), speculative_verified_rounds: (?P<rounds>\d+)'
)


def observations(log, request, timing, timezone):
    first = timing['SQLite_first_request_wall']
    last = timing['SQLite_last_request_wall']
    by_id = {}
    for line in log.splitlines():
        match = COMPLETION.search(line)
        if match is None or int(match['input']) != request['input_tokens']:
            continue
        stamp = datetime.strptime(match['stamp'], '%Y%m%d %H:%M:%S.%f')
        timestamp = stamp.replace(tzinfo=timezone).timestamp()
        if not first <= timestamp <= last + 1:
            continue
        if match['id'] in by_id or int(match['hits']) != 0:
            raise ValueError('Repeated or cached completion inside the validated phase')
        if int(match['output']) != request['output_tokens'] or match['output'] != match['max']:
            raise ValueError('Server completion length differs from the qualified workload')
        by_id[match['id']] = {'finish_s': timestamp - first,
                              **{field: float(match[field]) for field in ('ttft', 'total', 'tpot')},
                              **{field: int(match[field]) for field in ('accepted', 'proposed', 'rounds')}}
    if len(by_id) != request['successful']:
        raise ValueError('Server and client completion counts differ')
    return sorted(by_id.values(), key=lambda item: item['finish_s'])


def summarize(rows):
    accepted = sum(row['accepted'] for row in rows)
    proposed = sum(row['proposed'] for row in rows)
    rounds = sum(row['rounds'] for row in rows)
    return {'requests': len(rows), 'first_finish_s': rows[0]['finish_s'], 'last_finish_s': rows[-1]['finish_s'],
            'ttft_mean_ms': mean(row['ttft'] for row in rows),
            'ttft_median_ms': median(row['ttft'] for row in rows),
            'tpot_mean_ms': mean(row['tpot'] for row in rows),
            'total_mean_ms': mean(row['total'] for row in rows),
            'accepted_draft_tokens': accepted, 'proposed_draft_tokens': proposed, 'verified_rounds': rounds,
            'weighted_draft_acceptance': accepted / proposed}


def read_qualified_streams(phase_dir, req, client, load_times):
    detail = phase_dir / req['details']
    if hashlib.sha256(detail.read_bytes()).hexdigest() != req['details_sha256']:
        raise ValueError('The AISBench detail source differs from its qualified digest')
    rows = [json.loads(line) for line in detail.read_text().splitlines() if line.strip()]
    if len(rows) != req['successful'] or any(not row['success'] for row in rows):
        raise ValueError('Unexpected SQLite detail coverage')
    database_names = {row['db_name'] for row in rows}
    database_name, = database_names
    database = detail.parent / 'db_data' / database_name
    digest = hashlib.sha256(database.read_bytes()).hexdigest()
    if digest not in client['source_sha256'].values():
        raise ValueError('The SQLite stream source differs from the client evidence')
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        streams = [load_times(connection, row['time_points']['__db_ref__']) for row in rows]
    return digest, streams


def stream_gap(phase_dir, req, client, load_times, gap):
    digest, streams = read_qualified_streams(phase_dir, req, client, load_times)
    origin = min(times[0] for times in streams)
    begin, end = (point + origin for point in gap)
    frames = sorted(stamp for times in streams for stamp in times[1:-1] if begin < stamp < end)
    frame_marks = [begin, *frames, end]
    quiet_begin, quiet_end = max(zip(frame_marks, frame_marks[1:]), key=lambda pair: pair[1] - pair[0])
    overlapped_silences = [max(0, min(b, end) - max(a, begin))
                           for times in streams for a, b in zip(times[1:], times[2:-1])]
    return {'database_sha256': digest, 'received_frames_inside': len(frames),
            'requests_with_first_frame_inside': sum(begin < times[1] < end for times in streams),
            'requests_with_frames_inside': sum(any(begin < s < end for s in times[1:-1]) for times in streams),
            'longest_interval_without_any_frame_s': [quiet_begin - origin, quiet_end - origin],
            'max_gap_between_any_frames_including_edges_s': quiet_end - quiet_begin,
            'requests_still_in_stream_at_gap_start': sum(times[1] <= quiet_begin < times[-1] for times in streams),
            'requests_waiting_for_first_frame_at_gap_start': sum(times[0] <= quiet_begin < times[1] for times in streams),
            'requests_starting_in_gap': sum(quiet_begin < times[0] < quiet_end for times in streams),
            'max_single_request_frame_gap_within_window_s': max(overlapped_silences, default=0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('validated', type=Path)
    parser.add_argument('client_timeline', type=Path)
    parser.add_argument('--server-timezone', required=True)
    parser.add_argument('--stream-reader', type=Path, help='Original Foundry analyze_stream_timeline.py')
    args = parser.parse_args()
    raw = {key: getattr(args, key).read_bytes() for key in ('log', 'validated', 'client_timeline')}
    proof = json.loads(raw['validated'])
    client = json.loads(raw['client_timeline'])['phase']
    req, timing, aisbench = (proof[k] for k in ('request', 'timing', 'aisbench'))
    if (req['phase'] != 'formal' or not proof['steady_activity_passed']
            or req['details_sha256'] not in client['source_sha256'].values()):
        raise ValueError('An audited formal phase and its linked client timeline are required')
    rows = observations(raw['log'].decode(), req, timing, ZoneInfo(args.server_timezone))
    ends = sorted(row['end'] for row in client['timestamps_s'])
    if len(rows) != len(ends):
        raise ValueError('Client timeline does not cover the qualified phase')
    ranks = [(i, b['finish_s'] - a['finish_s']) for i, (a, b) in enumerate(zip(rows, rows[1:]), 1)]
    split, gap = max(ranks, key=lambda entry: entry[1])
    result = {
        'scope': 'Server completion log and same-phase client timing. Ordered finish marks check window coverage; request identities are not linked.',
        'sha256': {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()},
        'input_tokens': req['input_tokens'], 'output_tokens': req['output_tokens'],
        'server': summarize(rows),
        'client': {key: aisbench[key] for key in ('ttft_mean_ms', 'tpot_mean_ms', 'e2el_mean_ms', 'duration_s')},
        'max_sorted_finish_difference_s': max(abs(row['finish_s'] - end) for row, end in zip(rows, ends)),
        'largest_inter_completion_gap_s': gap,
        'completion_groups_at_largest_gap': [summarize(rows[:split]), summarize(rows[split:])],
    }
    if args.stream_reader:
        load_times = runpy.run_path(str(args.stream_reader))['load_times']
        result['client_stream_in_completion_gap'] = stream_gap(
            args.validated.parent, req, client, load_times,
            (rows[split - 1]['finish_s'], rows[split]['finish_s']))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
