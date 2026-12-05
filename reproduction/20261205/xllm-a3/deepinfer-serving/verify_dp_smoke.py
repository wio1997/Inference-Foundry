"""Exercise all four DP driver slots before the AISBench timing window."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


MODEL = 'Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8'
PROMPTS = (
    'Continue with a sentence about arithmetic: two plus two equals',
    'Write one sentence about how light travels through glass.',
    'Complete this sentence about weather: when the air cools,',
    'Briefly describe why a bicycle can move forward.',
)


def request_completion(url: str, prompt: str) -> dict:
    request = Request(url, data=json.dumps({
        'model': MODEL, 'prompt': prompt, 'max_tokens': 16, 'min_tokens': 16,
        'temperature': 0, 'ignore_eos': True,
    }).encode(), headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
        result = json.load(response)
    if result['usage']['completion_tokens'] != 16 or not result['choices'][0]['text'].strip():
        raise ValueError(f'Invalid generation usage: {result.get("usage")}')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
        results = [pool.submit(request_completion, args.url, prompt) for prompt in PROMPTS]
        responses = [future.result() for future in results]
    args.out.write_text(json.dumps(responses, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
