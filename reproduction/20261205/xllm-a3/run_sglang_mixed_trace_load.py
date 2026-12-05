"""Feed the frozen Foundry requests at C16 through the traced OpenAI route."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from threading import Barrier
from urllib.request import Request
import uuid


URL = 'http://127.0.0.1:18167/v1/completions'
MODEL = 'Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8'
OUTPUT_TOKENS = 1024
CONCURRENCY = 16


def frozen_requests(runtime, input_length):
    directory = runtime.resolve()
    manifest = json.loads((directory / 'datasets/manifest.json').read_bytes())
    filename = f'formal_input_{input_length}.jsonl'
    entry, = (row for row in manifest['profiles'] if row['path'] == f'/task/datasets/{filename}')
    data = (directory / 'datasets' / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError('Frozen formal-input fingerprint differs')
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(rows) != 32 or any(row['max_out_len'] != OUTPUT_TOKENS for row in rows):
        raise ValueError('Expected the original 32 requests with fixed output length 1024')
    return rows, entry['sha256']


def sample(rows, args, probe):
    barrier = Barrier(CONCURRENCY, timeout=30)
    prefix = 'mix-bg-' + uuid.uuid4().hex

    def one(item):
        index, row = item
        rid = args.rid if index == args.target_index else f'{prefix}-{index}'
        trace = '00-' + uuid.uuid4().hex + '-' + uuid.uuid4().hex[:16] + '-01'
        payload = {
            'model': MODEL, 'prompt': row['question'], 'stream': True, 'rid': rid,
            'temperature': 0.0, 'ignore_eos': True, 'min_tokens': OUTPUT_TOKENS,
            'max_tokens': OUTPUT_TOKENS, 'stream_options': {'include_usage': True},
        }
        http = Request(URL, data=json.dumps(payload).encode(), headers={
            'Content-Type': 'application/json', 'X-Request-Id': rid, 'traceparent': trace,
        })
        if index < CONCURRENCY:
            barrier.wait()
        observed = probe.capture(http, 1200, rid, 1)
        start, headers, end, frames, finishes, usage, _, _ = observed
        if index == args.target_index:
            with (args.out / 'client.jsonl').open('x', encoding='utf-8') as stream:
                probe.report(stream, rid, trace, observed)
        if usage.get('prompt_tokens') != args.input_tokens or usage.get('completion_tokens') != OUTPUT_TOKENS:
            raise ValueError(f'Served token lengths differ for request slot {index}')
        if set(finishes.values()) != {'length'}:
            raise ValueError(f'Unexpected finish reason for request slot {index}')
        first, = [mark for mark, kinds, _ in frames if 'content' in kinds][:1]
        return {'rid': rid, 'slot': index, 'start_ns': start, 'headers_ns': headers,
                'first_content_ns': first, 'end_ns': end, 'input_tokens': args.input_tokens,
                'output_tokens': OUTPUT_TOKENS, 'diagnostic_target': index == args.target_index}

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        return list(pool.map(one, enumerate(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--trace-tools', type=Path, required=True)
    parser.add_argument('--input-tokens', type=int, choices=(131072, 262144), required=True)
    parser.add_argument('--rid', required=True)
    parser.add_argument('--target-index', type=int, choices=range(32), default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trace_tools.resolve()))
    import probe

    rows, digest = frozen_requests(args.runtime, args.input_tokens)
    args.out.mkdir(parents=True, exist_ok=False)
    results = sample(rows, args, probe)
    (args.out / 'wave.json').write_text(json.dumps({
        'scope': 'Diagnostic OpenAI request replay; host-side SSE timing',
        'data_sha256': digest, 'concurrency': CONCURRENCY, 'requests': results,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
