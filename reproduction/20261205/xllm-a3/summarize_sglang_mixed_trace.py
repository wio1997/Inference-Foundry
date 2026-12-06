#!/usr/bin/env python3
"""Summarize one fixed-shape SGLang trace without duplicating tensor-parallel work."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


def read_json(root, name, hashes, lines=False):
    data = (root / name).read_bytes()
    hashes[str(name)] = hashlib.sha256(data).hexdigest()
    return [json.loads(line) for line in data.splitlines()] if lines else json.loads(data)


def timings(events):
    groups = defaultdict(list)
    for event in events:
        if event.get('mode') in ('prefill', 'decode') and 'step' in event:
            groups[(event['mode'], event['phase'])].append((event['end_ns'] - event['start_ns']) / 1e6)
    output = defaultdict(dict)
    for (mode, phase), durations in sorted(groups.items()):
        output[mode][phase] = {'count': len(durations), 'median_ms': median(durations), 'max_ms': max(durations),
                               'sum_ms': sum(durations)}
    return dict(output)


def decode_wait_by_following_batch(events):
    submitted = {row['scheduler_step']: row for row in events
                 if row['phase'] == 'scheduler.run_batch' and 'scheduler_step' in row}
    groups = defaultdict(list)
    for row in events:
        if row['phase'] != 'scheduler.result_wait' or row.get('mode') != 'decode':
            continue
        following = submitted.get(row.get('scheduler_step', -2) + 1)
        if following is None:
            label = 'following_batch_not_observed_for_target'
        elif row['start_ns'] <= following['start_ns'] <= following['end_ns'] <= row['end_ns']:
            label = 'following_target_batch_submitted_before_recovery'
        else:
            label = 'following_target_batch_outside_wait'
        groups[label].append((row['end_ns'] - row['start_ns']) / 1e6)
    return {key: {'count': len(values), 'median_ms': median(values), 'max_ms': max(values)}
            for key, values in sorted(groups.items())}


def decode_wait_by_following_mode(events):
    groups = defaultdict(list)
    for event in events:
        if (event['phase'], event.get('mode')) != ('scheduler.result_wait', 'decode'):
            continue
        following = event.get('following_batch_mode', 'no_following_submission_observed')
        groups[following, event.get('following_global_extend')].append(event)
    observations = []
    for (mode, extend), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        item = {
            'following_mode': mode, 'global_extend': extend, 'count': len(rows),
            'median_wait_ms': median((row['end_ns'] - row['start_ns']) / 1e6 for row in rows),
            'median_following_host_ms': median(row.get('following_batch_host_ns', 0) / 1e6 for row in rows)
            if mode != 'no_following_submission_observed' else None,
        }
        measured = [row for row in rows if 'copy_status_before_following' in row]
        if measured:
            item['copy_status_before_following'] = dict(Counter(
                row['copy_status_before_following'] for row in measured))
            durations = [row['copy_query_ns'] / 1e6 for row in measured]
            item['copy_query_median_ms'] = median(durations)
            item['copy_query_max_ms'] = max(durations)
        observations.append(item)
    return observations


def decode_copy_readiness(events):
    target_steps = sorted({row['scheduler_step'] for row in events
                           if row['phase'] == 'scheduler.run_batch' and 'scheduler_step' in row})
    successor = dict(zip(target_steps, target_steps[1:]))
    groups = defaultdict(list)
    for row in events:
        if (row['phase'], row.get('mode')) != ('scheduler.result_wait', 'decode'):
            continue
        step = row['scheduler_step']
        next_target = successor.get(step)
        target_offset = next_target - step if next_target is not None else None
        actual_offset = row['following_scheduler_step'] - step if 'following_scheduler_step' in row else None
        mode = row.get('following_batch_mode')
        status = row.get('copy_status_before_following', 'not_observed')
        wait_ns = row['end_ns'] - row['start_ns']
        following_ns = row.get('following_batch_host_ns')
        if wait_ns < 0 or (following_ns is not None and not 0 <= following_ns <= wait_ns):
            raise ValueError('The following host submission is outside its result-wait boundary')
        key = (target_offset, actual_offset, mode, row.get('following_global_extend'), status)
        groups[key].append((wait_ns, following_ns))

    output = []
    for (target_offset, actual_offset, mode, extend, status), spans in sorted(groups.items(), key=lambda item: str(item[0])):
        durations = [host for _, host in spans if host is not None]
        output.append({
            'next_target_submission_offset': target_offset,
            'observed_following_submission_offset': actual_offset,
            'following_mode': mode,
            'global_extend': extend,
            'previous_copy_status_at_following_entry': status,
            'rounds': len(spans),
            'result_wait_median_ms': median(wait for wait, _ in spans) / 1e6,
            'following_host_median_ms': median(durations) / 1e6 if durations else None,
            'remaining_host_wait_median_ms': median(wait - host for wait, host in spans if host is not None) / 1e6
            if durations else None,
        })
    return output


def prefill_chunk_windows(events):
    chunks = [row for row in events if row['phase'] == 'scheduler.target_work']
    phases = ('worker.forward_call', 'scheduler.run_batch', 'scheduler.result_wait',
              'scheduler.select', 'scheduler.dispatch_gap', 'scheduler.process_batch_result')
    durations = {phase: {row['step']: (row['end_ns'] - row['start_ns']) / 1e6
                         for row in events if row['phase'] == phase and row.get('mode') == 'prefill'}
                 for phase in phases}
    windows = []
    prior_tokens = 0
    # Keep the observed 64K slices on fixed 8K chunks. Retain the real token
    # counts for a future trace that uses a different chunk size.
    for start in range(0, len(chunks), 8):
        group = chunks[start:start + 8]
        steps = [row['step'] for row in group]
        new_tokens = sum(row['scheduled_tokens'] for row in group)
        windows.append({'first_chunk': start + 1, 'last_chunk': start + len(group),
                        'prior_prompt_work_tokens': prior_tokens, 'new_tokens': new_tokens,
                        'median_ms': {phase: median(samples[step] for step in steps)
                                      for phase, samples in durations.items() if all(step in samples for step in steps)}})
        prior_tokens += new_tokens
    frontend = ('scheduler.select', 'scheduler.dispatch_gap', 'scheduler.process_batch_result')
    intervals = sorted((row['start_ns'], row['end_ns']) for row in events
                       if row['phase'] in frontend and row.get('mode') == 'prefill')
    covered = 0
    previous_end = 0
    for begin, end in intervals:
        covered += max(0, end - max(begin, previous_end))
        previous_end = max(previous_end, end)
    return {'chunks': windows, 'selected_frontend_interval_union_ms': covered / 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--input-tokens', type=int, choices=(32768, 65536, 131072, 262144), default=262144)
    parser.add_argument('--dataset-sha256')
    args = parser.parse_args()
    hashes = {}
    wave = read_json(args.run, 'client/wave.json', hashes)
    requests = wave['requests']
    target, = (row for row in requests if row['diagnostic_target'])
    if len(requests) != 32 or wave['concurrency'] != 16 or any(
        (row['input_tokens'], row['output_tokens']) != (args.input_tokens, 1024) for row in requests
    ):
        raise ValueError('The expected 32-request C16/1024 workload or input length was not preserved')
    if args.dataset_sha256 is not None and wave['data_sha256'] != args.dataset_sha256:
        raise ValueError('The diagnostic workload differs from the frozen input')
    client_events = read_json(args.run, 'client/client.jsonl', hashes, lines=True)
    worker_events = []
    for path in sorted((args.run / 'events').glob('scheduler-*.jsonl')):
        worker_events.append(read_json(args.run, path.relative_to(args.run), hashes, lines=True))
    if len(worker_events) != 4:
        raise ValueError('Expected the four tensor-parallel ranks of the target request')
    reference = worker_events[0]
    ranks = sorted({event['rank'] for events in worker_events for event in events})
    dp_rank, = {event['dp_rank'] for events in worker_events for event in events}
    selected = [[(row['step'], row['mode'], row['batch_size']) for row in events if row['phase'] == 'scheduler.select']
                for events in worker_events]
    if any(rows != selected[0] for rows in selected[1:]):
        raise ValueError('Tensor-parallel replicas differ on observed scheduling steps')
    work = sum(row['scheduled_tokens'] for row in reference if row['phase'] == 'scheduler.target_work')
    if work != target['input_tokens']:
        raise ValueError('Observed per-request Prefill token work differs from the replay')
    first, = (row for row in reference if row['phase'] == 'scheduler.first_output_progress')
    queue, = (row for row in reference if row['phase'] == 'queue.initial')
    output = {
        'scope': 'Isolated SGLang 910C C16 diagnostic on the pinned fusion build. Worker calls are host intervals; no device duration or formal performance claim.',
        'input_sha256': wave['data_sha256'], 'source_sha256': hashes,
        'successful_requests': len(requests), 'concurrency': wave['concurrency'],
        'target_slot': target['slot'], 'input_tokens': target['input_tokens'], 'output_tokens': target['output_tokens'],
        'client_first_frame_s': (target['first_content_ns'] - target['start_ns']) / 1e9,
        'client_done_s': (target['end_ns'] - target['start_ns']) / 1e9,
        'client_events': len(client_events),
        'target_tp_ranks': ranks, 'target_dp_rank': dp_rank, 'analysis_rank': reference[0]['rank'],
        'scheduler_observed_modes': dict(Counter(mode for _, mode, _ in selected[0])),
        'scheduler_observed_batch_sizes': dict(Counter(size for _, _, size in selected[0])),
        'scheduler_queue_ms': (queue['end_ns'] - queue['start_ns']) / 1e6,
        'scheduler_first_selected_to_output_progress_s': (first['end_ns'] - first['start_ns']) / 1e9,
        'observed_target_prefill_tokens': work,
        'target_prefill_by_context': prefill_chunk_windows(reference),
        'host_timings': timings(reference),
        'decode_result_wait_by_following_batch': decode_wait_by_following_batch(reference),
    }
    if any('following_batch_mode' in row for row in reference):
        output['decode_result_wait_by_following_mode'] = decode_wait_by_following_mode(reference)
        output['decode_copy_readiness_by_tp_rank'] = {
            str(events[0]['rank']): decode_copy_readiness(events) for events in worker_events
        }
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
