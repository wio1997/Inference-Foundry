"""Compare xLLM native request statistics with verified client phases."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean


ENTRY = re.compile(
    r'^I(\d{8} \d\d:\d\d:\d\d\.\d+) .*request\.cpp:169\].*'
    r'prompt_tokens: (\d+), num_prefix_cache_tokens: (\d+), generated_tokens: (\d+), '
    r'ttft: ([\d.]+)ms, total_latency: ([\d.]+)ms, avg tpot: ([\d.]+)ms',
    re.MULTILINE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    bench = run / 'aisbench'
    boundaries = [json.loads(line) for line in (bench / 'phase_boundaries.jsonl').read_text().splitlines()]
    records = []
    for stamp, length, hits, output, ttft, e2el, tpot in ENTRY.findall((run / 'rank-0.log').read_text(errors='replace')):
        arrival = datetime.strptime(stamp, '%Y%m%d %H:%M:%S.%f').timestamp()
        records.append((arrival, int(length), int(hits), int(output), float(ttft), float(e2el), float(tpot)))

    results = []
    for file in sorted(bench.glob('formal_*_validated.json')):
        proof = json.loads(file.read_bytes())
        if not proof['steady_activity_passed'] or not proof['xllm_counters']['zero_prefix_hits_with_expected_admissions']:
            continue
        client = proof['aisbench']
        length = client['input_tokens']
        phase = {row['stage']: row['wall_epoch_seconds'] for row in boundaries
                 if row['input_tokens'] == length and row['phase'] == 'formal'}
        matching = [row for row in records if phase['before_CLI'] <= row[0] <= phase['after_CLI']
                    and row[1:4] == (length, 0, 1024)]
        if len(matching) != client['successful_requests']:
            raise ValueError(f'Native request count differs at {length}: {len(matching)}')
        results.append({
            'input_tokens': length, 'requests': len(matching),
            'server_ttft_mean_ms': mean(row[4] for row in matching),
            'server_e2el_mean_ms': mean(row[5] for row in matching),
            'server_tpot_mean_ms': mean(row[6] for row in matching),
            'client_ttft_mean_ms': client['ttft_mean_ms'],
            'client_tpot_mean_ms': client['tpot_mean_ms'],
        })
    print(json.dumps(sorted(results, key=lambda row: row['input_tokens']), indent=2))


if __name__ == '__main__':
    main()
