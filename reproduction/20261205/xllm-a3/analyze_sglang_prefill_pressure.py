#!/usr/bin/env python3
"""Read SGLang phase and draft statistics from an existing 256K diagnostic."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median


LINE = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+ PID\d+\] (Prefill|Decode) batch, (.*)')
PREFILL = re.compile(r'#new-token: (\d+), #cached-token: (\d+)')
DECODE = re.compile(r'#running-req: (\d+),.*?accept len: ([\d.]+), accept rate: ([\d.]+), npu graph: (True|False), '
                    r'gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime_run', type=Path)
    args = parser.parse_args()
    raw = (args.runtime_run / 'server.log').read_bytes()
    wave_raw = (args.runtime_run / 'client/wave.json').read_bytes()
    wave = json.loads(wave_raw)
    rows = wave['requests']
    if wave['concurrency'] != 16 or len(rows) != 32 or any(
        (row['input_tokens'], row['output_tokens']) != (262144, 1024) for row in rows
    ):
        raise ValueError('Expected 32 actual 256K/1024 diagnostic requests at C16')
    parsed = [match.groups() for line in raw.decode(errors='replace').splitlines()
              if (match := LINE.match(line)) is not None]
    long_prefills = [(stamp, int(dp), int(match[1]), int(match[2]))
                     for stamp, dp, mode, body in parsed if mode == 'Prefill'
                     and (match := PREFILL.search(body)) is not None and int(match[1]) == 8192]
    if not long_prefills:
        raise ValueError('No logs for the 8192-token chunks of the fixed diagnostic')
    begin = min(row[0] for row in long_prefills)
    last_global_prefill = max(row[0] for row in long_prefills)
    work = Counter()
    chunks = Counter()
    for _, rank, tokens, _ in long_prefills:
        work[rank] += tokens
        chunks[rank] += 1
    if sum(work.values()) != 32 * 262144 or set(work) != set(range(4)):
        raise ValueError('The logged full-sized chunks do not reconcile with the fixed request workload')

    groups = defaultdict(list)
    for stamp, dp, mode, body in parsed:
        if mode != 'Decode' or stamp < begin or (match := DECODE.search(body)) is None:
            continue
        phase = ('before_final_prefill_log' if stamp < last_global_prefill else
                 'after_final_prefill_log' if stamp > last_global_prefill else 'same_second_as_final_prefill_log')
        groups[phase, int(match[1])].append((int(dp), float(match[2]), float(match[3]),
                                               match[4] == 'True', float(match[5]), int(match[6])))
    print(json.dumps({
        'scope': 'One isolated SGLang diagnostic. Prefill rows account for logged full-sized chunks. Decode statistics are periodic server samples with coarse wall timestamps; phase differences do not establish causality.',
        'raw_server_log_sha256': hashlib.sha256(raw).hexdigest(),
        'client_wave_sha256': hashlib.sha256(wave_raw).hexdigest(),
        'dataset_sha256': wave['data_sha256'],
        'prefill_chunks_by_dp_rank': dict(sorted(chunks.items())),
        'prefill_tokens_by_dp_rank': dict(sorted(work.items())),
        'total_cached_tokens_reported_with_full_chunks': sum(row[3] for row in long_prefills),
        'decode_samples': [
            {'phase': phase, 'running_requests': size, 'samples': len(values),
             'dp_ranks': sorted({row[0] for row in values}), 'median_accept_length': median(row[1] for row in values),
             'median_accept_rate': median(row[2] for row in values), 'graph_samples': sum(row[3] for row in values),
             'median_logged_tps': median(row[4] for row in values), 'median_queue_requests': median(row[5] for row in values)}
            for (phase, size), values in sorted(groups.items())],
    }, indent=2))


if __name__ == '__main__':
    main()
