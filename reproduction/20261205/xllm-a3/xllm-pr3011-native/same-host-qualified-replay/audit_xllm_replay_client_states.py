"""Recompute the same-host replay's client-visible request-state windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def audit(profile, xllm, vllm, qualification_path, reference_path, readers, analyzer):
    inspect_phase = run_path(str(readers / 'export_sglang_receipt.py'))['inspect_phase']
    load_times = run_path(str(readers / 'analyze_stream_timeline.py'))['load_times']
    summarize = run_path(str(analyzer))['summarize']
    qualification = json.loads(qualification_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    x_raw = (xllm / f'formal_{profile}_validated.json').read_bytes()
    x_sha = sha256(x_raw).hexdigest()
    if qualification['input_tokens'] != profile or qualification['formal']['evidence_sha256'] != x_sha:
        raise ValueError('The xLLM receipt does not match the replay qualification')
    if not reference['full4_verified'] or reference['engine'] != 'vllm':
        raise ValueError('Expected the four-tier same-host vLLM reference')
    x = json.loads(x_raw)
    if not x['steady_activity_passed'] or not x['xllm_counters']['zero_prefix_hits_with_expected_admissions']:
        raise ValueError('Expected a cold, steady xLLM window')
    x_phase = {**x['request'], 'SQLite_timestamp_contract': x['timing'],
               'steady_activity': {'observed_activity': False}}
    v_phase, = (phase for phase in reference['phase_checks']
                if phase['phase'] == 'formal' and phase['input_tokens'] == profile)
    x_state = summarize(inspect_phase(xllm, x_phase, load_times))
    v_state = summarize(inspect_phase(vllm, v_phase, load_times))
    names = set(x_state['wall_by_client_state_s']) | set(v_state['wall_by_client_state_s'])
    return {
        'scope': 'Same-host request-state intervals computed from accepted client clocks.',
        'input_tokens': profile,
        'xllm_validated_sha256': x_sha,
        'vllm_accepted_phases_sha256': sha256(reference_path.read_bytes()).hexdigest(),
        'xllm': x_state,
        'vllm': v_state,
        'xllm_minus_vllm_s': {name: x_state['wall_by_client_state_s'].get(name, 0)
                             - v_state['wall_by_client_state_s'].get(name, 0) for name in sorted(names)},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=int)
    for name in ('xllm', 'vllm', 'qualification_path', 'reference_path', 'readers', 'analyzer'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
