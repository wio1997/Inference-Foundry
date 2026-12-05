"""Verify four concurrent completions with enough rows for the prefill paths."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def generate(model: str, index: int) -> dict:
    items = ' '.join(f'Checkpoint {number} contains a stable reference value.' for number in range(96))
    prompt = f'Sequence {index}. {items} Summarize the sequence in one sentence.'
    body = {
        'model': model, 'prompt': prompt, 'temperature': 0, 'max_tokens': 16,
        'min_tokens': 16, 'ignore_eos': True,
    }
    opener = build_opener(ProxyHandler({}))
    request = Request('http://127.0.0.1:18167/v1/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=300) as response:
        completion = json.load(response)
    usage = completion['usage']
    if usage['prompt_tokens'] <= 128 or usage['completion_tokens'] != 16 or not completion['choices'][0]['text'].strip():
        raise ValueError(f'Invalid Prefill smoke response: {usage}')
    return completion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    model, = json.loads(args.models.read_bytes())['data']
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(generate, model['id'], rank) for rank in range(4)]
        responses = [item.result() for item in futures]
    if len({row['id'] for row in responses}) != 4:
        raise ValueError('Expected four distinct responses')
    args.result.write_text(json.dumps(responses, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
