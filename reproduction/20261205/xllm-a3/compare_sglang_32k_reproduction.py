#!/usr/bin/env python3
"""Compare matched request timing and frame cadence for two 32K SGLang runs."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3
from statistics import mean, median


def timing(points):
    if len(points) < 3:
        raise ValueError('The request has no stream timing')
    frames = points[1:-1]
    gaps = [right - left for left, right in zip(frames, frames[1:])]
    return {'ttft_s': points[1] - points[0], 'e2e_s': points[-1] - points[0],
            'stream_s': frames[-1] - frames[0], 'received_frames': len(frames),
            'long_frame_gaps': sum(gap > 0.25 for gap in gaps),
            'long_gap_wall_s': sum(gap for gap in gaps if gap > 0.25),
            'max_frame_gap_s': max(gaps, default=0)}


def collect(detail, reader):
    raw = detail.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    load_times = runpy.run_path(str(reader))['load_times']
    requests = []
    with ExitStack() as stack:
        databases = {}
        for row in rows:
            if not row['success'] or (row['input_tokens'], row['output_tokens']) != (32768, 1024):
                raise ValueError('Input is not a complete 32K/1024 run')
            name = row['db_name']
            if name not in databases:
                path = (detail.parent / 'db_data' / name).resolve()
                databases[name] = (stack.enter_context(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)),
                                   hashlib.sha256(path.read_bytes()).hexdigest())
            database = databases[name][0]
            points = load_times(database, row['time_points']['__db_ref__'])
            input_bytes = json.dumps(row['input'], ensure_ascii=False).encode()
            requests.append({'id': row['data_id'], 'input_sha256': hashlib.sha256(input_bytes).hexdigest(),
                             **timing(points)})
    return {'source_details_sha256': hashlib.sha256(raw).hexdigest(),
            'source_database_sha256': [pair[1] for pair in databases.values()], 'requests': requests}


def compare(historical, current):
    history_raw = historical.read_bytes()
    before = {row['data_id']: {'id': row['data_id'], 'input_sha256': row['input_sha256'],
                              **timing(row['time_points_s'])} for row in json.loads(history_raw)
              if row['success'] and (row['input_tokens'], row['output_tokens']) == (32768, 1024)}
    proof = json.loads(current.read_bytes())
    after = {row['id']: row for row in proof['requests']}
    if len(proof['requests']) != 32 or len(before) != 32 or before.keys() != after.keys():
        raise ValueError('The source request IDs do not reconcile')
    if any(before[i]['input_sha256'] != after[i]['input_sha256'] for i in before):
        raise ValueError('At least one matched input differs')
    columns = ('ttft_s', 'e2e_s', 'stream_s', 'received_frames', 'long_frame_gaps', 'long_gap_wall_s', 'max_frame_gap_s')
    changes = {}
    for column in columns:
        differences = [after[i][column] - before[i][column] for i in before]
        changes[column] = {'historical_mean': mean(row[column] for row in before.values()),
                           'current_mean': mean(row[column] for row in after.values()),
                           'median_paired_delta': median(differences),
                           'matched_rows_with_increase': sum(value > 0 for value in differences)}
    return {'scope': 'Matched AISBench client timing. Frame count is not generated token count or a direct measure of speculative acceptance.',
            'request_count': 32, 'input_tokens': 32768, 'output_tokens': 1024,
            'historical_requests_sha256': hashlib.sha256(history_raw).hexdigest(),
            'current_details_sha256': proof['source_details_sha256'],
            'current_sqlite_sha256': proof['source_database_sha256'], 'matched_statistics': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    capture = actions.add_parser('collect')
    capture.add_argument('detail', type=Path)
    capture.add_argument('stream_reader', type=Path)
    report = actions.add_parser('compare')
    report.add_argument('historical', type=Path)
    report.add_argument('current', type=Path)
    args = parser.parse_args()
    data = collect(args.detail, args.stream_reader) if args.action == 'collect' else compare(args.historical, args.current)
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
