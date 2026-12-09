"""Pair the accepted DeepInfer and vLLM cold 128K client streams by frozen input."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def compare(deepinfer, independent, vllm, reader, timeline):
    reader = run_path(str(reader))
    load_times = run_path(str(timeline))['load_times']
    raw = (deepinfer / 'formal_131072_validated.json').read_bytes()
    checked = json.loads(independent.read_bytes())
    formal, = (row for row in checked['phases'] if row['phase'] == 'formal' and row['input_tokens'] == 131072)
    digest = sha256(raw).hexdigest()
    if checked['engine'] != 'deepinfer' or formal['accepted_request_receipt_sha256'] != digest:
        raise ValueError('The independent audit does not match the native formal phase')
    if (formal['valid_requests'], formal['peak_client_concurrency'], formal['output_tokens_per_request']) != (32, 16, 1024):
        raise ValueError('The DeepInfer formal workload differs from the reference')
    native = json.loads(raw)
    request = native['request']
    if not (request['exact_actual_inputs_match_shared_dataset'] and native['steady_activity_passed']):
        raise ValueError('The DeepInfer phase did not pass frozen data and steady checks')
    a = reader['read_streams'](deepinfer, request, load_times)
    b, reference_sha = reader['formal'](vllm, load_times, 131072)
    if a.keys() != b.keys():
        raise ValueError('The frozen DeepInfer and vLLM input sets differ')

    a0, b0 = (min(row[0] for row in rows.values()) for rows in (a, b))
    order_a = sorted(a, key=lambda k: a[k][0])
    first_b = set(sorted(b, key=lambda k: b[k][0])[:16])
    rows = []
    for key in order_a:
        a_start, a_first, a_end = a[key][0], a[key][1], a[key][-1]
        b_start, b_first, b_end = b[key][0], b[key][1], b[key][-1]
        rows.append({'input_sha256': key, 'deepinfer_initial_wave': key in order_a[:16],
                     'vllm_initial_wave': key in first_b,
                     'deepinfer_minus_vllm_submit_s': (a_start-a0) - (b_start-b0),
                     'deepinfer_minus_vllm_ttft_s': (a_first-a_start) - (b_first-b_start),
                     'deepinfer_minus_vllm_post_first_s': (a_end-a_first) - (b_end-b_first)})
    tail_a = max(a, key=lambda key: a[key][-1])
    tail_b = max(b, key=lambda key: b[key][-1])
    return {
        'scope': 'Exact same-host cold inputs, client clocks from both accepted formal windows.',
        'deepinfer_native_receipt_sha256': digest,
        'vllm_accepted_phases_sha256': reference_sha,
        'matching_first_wave': len(set(order_a[:16]) & first_b),
        'first_wave_median_ttft_delta_s': median(row['deepinfer_minus_vllm_ttft_s'] for row in rows[:16]),
        'refill_wave_median_ttft_delta_s': median(row['deepinfer_minus_vllm_ttft_s'] for row in rows[16:]),
        'refill_wave_median_submit_delta_s': median(row['deepinfer_minus_vllm_submit_s'] for row in rows[16:]),
        'post_first_delta_median_s': median(row['deepinfer_minus_vllm_post_first_s'] for row in rows),
        'tails': {key: {'deepinfer': reader['stream_stats'](a[key], a0),
                        'vllm': reader['stream_stats'](b[key], b0)} for key in (tail_a, tail_b)},
        'last_deepinfer_input_sha256': tail_a,
        'last_vllm_input_sha256': tail_b,
        'requests': rows,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('deepinfer', 'independent', 'vllm', 'reader', 'timeline'):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
