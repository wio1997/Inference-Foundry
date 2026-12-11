"""Verify matched 64K requests, runtime geometry and actual row-plan hits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


METRICS = ('output_tps','ttft_mean_ms','ttft_p99_ms','tpot_mean_ms','tpot_p99_ms')
QUALITY = 'bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057'
HITS = re.compile(rb'TASK18_ROW_SMLA_PLAN_HIT rank=(\d+) hits=(\d+) local_end=(\d+) wall_ns=(\d+)')


def completion(records):
    anchor = min(row[0] for row in records.values())
    last_first = max(row[1] for row in records.values())
    last = max(records, key=lambda key: records[key][-1])
    tail = sorted((row[-1] - last_first for row in records.values() if row[-1] > last_first), reverse=True)
    return {'last_first_token_s':last_first-anchor, 'last_completed_input_sha256':last,
            'active_at_last_first_token':len(tail), 'top_remaining_s':tail[:3]}


def request_clock(records, key):
    row=records[key]
    anchor=min(samples[0] for samples in records.values())
    return {'submit_s':row[0]-anchor, 'ttft_s':row[1]-row[0], 'post_first_s':row[-1]-row[1], 'done_s':row[-1]-anchor}


def audit(root, control, tools):
    spec = json.loads((root/'row-smla-plan-pair.json').read_bytes())
    candidate = (root/spec['candidate']).resolve(strict=True)
    assert candidate.is_relative_to(root)
    actual_source = (candidate/'smla-plan-source.sha256').read_text().split()[0]
    assert actual_source == spec['source_candidate_sha256']
    formal = run_path(str(tools/'audit_cann93_cold32_stream_tail.py'))['formal']
    phases = run_path(str(tools/'compare_vllm_image_stream_phases.py'))['phases']
    score = run_path(str(tools/'audit_cold64_prefill_overlap_pair.py'))
    values, clocks, outputs = {}, {}, {}
    for label, arm in (('control',control),('candidate',candidate)):
        assert (arm/'formal.exit').read_text().strip() == '0'
        assert sha256((arm/'fixed-answer-65536.json').read_bytes()).hexdigest() == QUALITY
        accepted = score['accepted'](arm)
        load = run_path(str(arm/'runtime/analyze_stream_timeline.py'))['load_times']
        outputs[label] = {}
        records, pin = formal(accepted,load,65536,predictions=outputs[label])
        if label == 'control':
            assert pin == spec['reference_accepted_sha256']
        phased = phases(records)
        data = json.loads(accepted.read_bytes())
        row, = (p for p in data['phase_checks'] if p['phase'] == 'formal' and p['input_tokens'] == 65536)
        log = (arm/'runtime/baseline/sglang/server.log').read_bytes()
        assert b'max_total_num_tokens=800000, chunked_prefill_size=8192, max_prefill_tokens=131072, max_running_requests=4' in log
        t = row['SQLite_timestamp_contract']
        hits = [(rank,count,end,wall) for rank,count,end,wall in (map(int,m) for m in HITS.findall(log))]
        in_window = {rank: max(n for rr,n,_,w in hits if rr == rank and w/1e9 <= t['SQLite_last_request_wall'])
                     for rank in {r for r,_,_,w in hits if w/1e9 <= t['SQLite_last_request_wall']}}
        if label == 'candidate':
            assert hits and set(in_window) == set(range(16)), in_window
        else:
            assert not hits
        values[label] = {'accepted_sha256':pin, 'metrics':score['latency'](accepted,sum(phased.values())),
                         'client_phase_seconds':phased, 'row_plan_hits_seen_by_rank':in_window}
        clocks[label] = records
    a,b = (clocks[label] for label in ('control','candidate'))
    assert a.keys() == b.keys() and len(b) == 32
    left,right = (values[r]['metrics'] for r in ('control','candidate'))
    completions = {label:completion(clocks[label]) for label in clocks}
    last_keys = {row['last_completed_input_sha256'] for row in completions.values()}
    matched_last = {k:{arm:request_clock(clocks[arm],k) for arm in clocks} for k in sorted(last_keys)}
    return {'scope':'Matched cold 64K, C16, 8192 rows and 800000 KV tokens per DP.',
            'arms':values, 'candidate_minus_control':{k:right[k]-left[k] for k in METRICS},
            'matched_inputs':len(a),'matched_free_outputs':sum(outputs['control'][k]==outputs['candidate'][k] for k in a),
            'completions':completions,'matched_last_requests':matched_last,
            'candidate_module_sha256':actual_source, 'fixed_answers_sha256':QUALITY}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','control','tools'):
        parser.add_argument(name,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
