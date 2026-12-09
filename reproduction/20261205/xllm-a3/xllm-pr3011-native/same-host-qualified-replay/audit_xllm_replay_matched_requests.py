"""Pair exact frozen inputs across one xLLM and one vLLM formal window."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def compare(xllm, vllm, profile, qualification, stream_reader, timeline):
    readers = run_path(str(stream_reader))
    load_times = run_path(str(timeline))['load_times']
    native_path = xllm / f'formal_{profile}_validated.json'
    raw = native_path.read_bytes()
    native_hash = sha256(raw).hexdigest()
    accepted = json.loads(qualification.read_bytes())
    if (accepted['input_tokens'], accepted['formal']['evidence_sha256']) != (profile, native_hash):
        raise ValueError('Native phase has a different qualification')
    native = json.loads(raw)
    x_request = native['request']
    if (x_request['input_tokens'], x_request['phase'], x_request['successful'],
            x_request['output_tokens'], x_request['max_concurrency']) != (profile, 'formal', 32, 1024, 16):
        raise ValueError('The xLLM workload differs from the comparison contract')
    if not (x_request['exact_actual_inputs_match_shared_dataset'] and native['steady_activity_passed']
            and native['xllm_counters']['zero_prefix_hits_with_expected_admissions']):
        raise ValueError('Expected a qualified xLLM cold phase')
    x_times = readers['read_streams'](xllm, x_request, load_times)
    v_times, v_hash = readers['formal'](vllm, load_times, profile)
    if x_times.keys() != v_times.keys():
        raise ValueError('The two runs do not contain the same frozen inputs')

    x_origin = min(values[0] for values in x_times.values())
    v_origin = min(values[0] for values in v_times.values())
    ordered = sorted(x_times, key=lambda key: x_times[key][0])
    v_initial = set(sorted(v_times, key=lambda key: v_times[key][0])[:16])
    rows = []
    for index, key in enumerate(ordered):
        a, b = x_times[key], v_times[key]
        rows.append({'input_sha256': key, 'xllm_initial_wave': index < 16,
                     'vllm_initial_wave': key in v_initial,
                     'xllm_minus_vllm_submit_s': (a[0] - x_origin) - (b[0] - v_origin),
                     'xllm_minus_vllm_ttft_s': (a[1] - a[0]) - (b[1] - b[0]),
                     'xllm_minus_vllm_post_first_s': (a[-1] - a[1]) - (b[-1] - b[1]),
                     'xllm_minus_vllm_end_from_first_submit_s': (a[-1] - x_origin) - (b[-1] - v_origin)})
    tail = max(x_times, key=lambda key: x_times[key][-1])
    return {'scope': 'Matched input payload hashes and SQLite client frames. Frame counts are not device rounds.',
            'input_tokens': profile, 'xllm_validated_sha256': native_hash, 'vllm_accepted_sha256': v_hash,
            'initial_wave_matching_inputs': len(set(ordered[:16]) & v_initial),
            'xllm_initial_wave_ttft_delta_median_s': median(r['xllm_minus_vllm_ttft_s'] for r in rows[:16]),
            'xllm_refill_wave_ttft_delta_median_s': median(r['xllm_minus_vllm_ttft_s'] for r in rows[16:]),
            'xllm_refill_wave_submit_delta_median_s': median(r['xllm_minus_vllm_submit_s'] for r in rows[16:]),
            'last_xllm_input': {'input_sha256': tail, 'xllm': readers['stream_stats'](x_times[tail], x_origin),
                                'vllm': readers['stream_stats'](v_times[tail], v_origin)},
            'requests': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=int)
    for name in ('xllm', 'vllm', 'qualification', 'stream_reader', 'timeline'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
