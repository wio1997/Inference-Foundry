"""Decompose the qualified cold 256K Engram comparison by client phase."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def decompose(records):
    rows = sorted((r['start'], r['first_token'], r['end']) for r in records)
    assert len(rows) == 32 and all(a <= b < c for a,b,c in rows)
    refill = rows[16][0]
    points = sorted({t for row in rows for t in row})
    elapsed = dict(waiting_only=0.0, mixed_before_first_refill=0.0, mixed_after_first_refill=0.0,
                   streaming_only=0.0, idle=0.0)
    for left,right in zip(points,points[1:]):
        mark = (left+right)/2
        waiting = sum(a <= mark < b for a,b,_ in rows)
        streaming = sum(b <= mark < c for _,b,c in rows)
        assert waiting + streaming <= 16
        if waiting and streaming:
            key = 'mixed_before_first_refill' if mark < refill else 'mixed_after_first_refill'
        elif waiting:
            key = 'waiting_only'
        else:
            key = 'streaming_only' if streaming else 'idle'
        elapsed[key] += right-left
    assert abs(sum(elapsed.values())-(points[-1]-points[0])) < 1e-6
    return {'first_refill_s':refill-points[0], 'seconds':elapsed}


def compare(root):
    proof_path = root/'engram-cold256-comparison.json'
    raw_proof = proof_path.read_bytes()
    proof = json.loads(raw_proof)
    dirs = json.loads((root/'engram-cold256-pair.json').read_bytes())['arms']
    assert (root/'pair.exit').read_text().strip() == '0'
    arms = {}
    for role in ('control','candidate'):
        raw = (root/dirs[role]['directory']/'independent-cold256.json').read_bytes()
        assert sha256(raw).hexdigest() == proof['arms'][role]['independent_receipt_sha256']
        result, = [r for r in json.loads(raw)['phases'] if r['phase']=='formal' and r['input_tokens']==262144]
        assert (result['valid_requests'], result['peak_client_concurrency'], result['output_tokens_per_request']) == (32,16,1024)
        detail = decompose(result['timestamps_s'])
        assert abs(sum(detail['seconds'].values())-result['client_duration_s']) < 1e-6
        arms[role] = detail
    base, active = (arms[role]['seconds'] for role in ('control','candidate'))
    return {'scope':'Same-source, same-host Engram projection reuse on/off. SQLite client time only.',
            'comparison_sha256':sha256(raw_proof).hexdigest(),'arms':arms,
            'candidate_minus_control_s':{name:active[name]-base[name] for name in base}}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(compare(parser.parse_args().root),indent=2,allow_nan=False))
