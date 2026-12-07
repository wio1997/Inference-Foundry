"""Exercise all four DP driver slots before the AISBench timing window."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


MODEL = 'Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8'
PROMPTS = (
    'Continue with a sentence about arithmetic: two plus two equals',
    'Write one sentence about how light travels through glass.',
    'Complete this sentence about weather: when the air cools,',
    'Briefly describe why a bicycle can move forward.',
)


def request_completion(url: str, prompt: str, output_tokens: int = 16, timeout_seconds: int = 180) -> dict:
    request = Request(url, data=json.dumps({
        'model': MODEL, 'prompt': prompt, 'max_tokens': output_tokens, 'min_tokens': output_tokens,
        'temperature': 0, 'ignore_eos': True,
    }).encode(), headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout_seconds) as response:
        result = json.load(response)
    if result['usage']['completion_tokens'] != output_tokens or not result['choices'][0]['text'].strip():
        raise ValueError(f'Invalid generation usage: {result.get("usage")}')
    return result


def long_capacity_probe(url: str, dataset: Path) -> dict:
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != '96800fc0904f5bee2cd90bd9f9ae9ad934123eeef616c52a0b2cd303a67becaf':
        raise ValueError('The fixed 256K input file does not match its validated digest')
    with dataset.open(encoding='utf-8') as stream:
        row = json.loads(next(stream))
    if row['max_out_len'] != 1024:
        raise ValueError('Expected 1024 output tokens in the selected 256K fixture')
    start = time.monotonic()
    result = request_completion(url, row['question'], output_tokens=1024, timeout_seconds=1200)
    elapsed = time.monotonic() - start
    if result['usage']['prompt_tokens'] != 262144 or result['choices'][0]['finish_reason'] != 'length':
        raise ValueError('The long request failed length verification')
    return {'scope': 'One same-model capacity request after four short requests. No performance claim.',
            'dataset_sha256': digest, 'dataset_row': 0, 'prompt_tokens': 262144, 'output_tokens': 1024,
            'wall_seconds': elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('out', type=Path)
    parser.add_argument('--capacity-input', type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
        results = [pool.submit(request_completion, args.url, prompt) for prompt in PROMPTS]
        responses = [future.result() for future in results]
    args.out.write_text(json.dumps(responses, ensure_ascii=False, indent=2) + '\n')
    if args.capacity_input:
        capacity = long_capacity_probe(args.url, args.capacity_input)
        args.out.with_name('long-prefill-smoke.json').write_text(json.dumps(capacity, indent=2) + '\n')


if __name__ == '__main__':
    main()
