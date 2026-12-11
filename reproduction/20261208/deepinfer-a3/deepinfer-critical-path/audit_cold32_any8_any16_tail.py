"""Match DeepInfer cold 32K ANY8 and ANY16 and locate the streaming tail."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


PIN = ('599fd21ca59b6259a5b28f0e6325df61935772e068c7f1ed8016d768e8bc2132',
       '0e2a3f1326f5c5c394dc2e406294390c9e5f81eab6b463c09d8e943b499cd8c0')


def load(run, pin, reader, load_times):
    root=run/'aisbench'
    raw=(root/'formal_32768_validated.json').read_bytes()
    assert sha256(raw).hexdigest()==pin
    report=json.loads(raw)
    phase=report['request']
    assert (phase['input_tokens'],phase['output_tokens'],phase['max_concurrency'])==(32768,1024,16)
    assert report['steady_activity_passed'] and phase['exact_actual_inputs_match_shared_dataset']
    preds={}
    times=reader(root,phase,load_times,predictions=preds)
    assert len(times)==len(preds)==32
    return times,preds


def tail(rows):
    first=min(trace[0] for trace in rows.values())
    final_first=max(trace[1] for trace in rows.values())
    last=max(rows,key=lambda key:rows[key][-1])
    leftovers=sorted((key for key,value in rows.items() if value[-1]>final_first),
                      key=lambda key:rows[key][-1],reverse=True)
    return {'last_first_token_s':final_first-first,'all_done_s':rows[last][-1]-first,
            'streaming_only_tail_s':rows[last][-1]-final_first,'active_at_last_first_token':len(leftovers),
            'last_request_sha256':last,
            'top_three_remaining_s':[rows[key][-1]-final_first for key in leftovers[:3]]}


def per_request(rows,key):
    first=min(trace[0] for trace in rows.values())
    request,token,done=rows[key][0],rows[key][1],rows[key][-1]
    return {'submit_s':request-first,'ttft_s':token-request,'post_first_s':done-token,'done_s':done-first}


def compare(any8, any16, reader, timeline):
    read=run_path(str(reader))['read_streams']
    load_times=run_path(str(timeline))['load_times']
    (base, pred8),(candidate, pred16) = (load(r,pin,read,load_times) for r,pin in zip((any8,any16),PIN))
    assert base.keys()==candidate.keys()
    left,right=(tail(rows) for rows in (base,candidate))
    lasts={key for key in (left['last_request_sha256'],right['last_request_sha256'])}
    old=sorted(base,key=lambda k:base[k][0])
    cohorts={}
    for cohort,keys in (('first_wave',old[:16]),('refill',old[16:])):
        diff=[per_request(candidate,k)['post_first_s']-per_request(base,k)['post_first_s'] for k in keys]
        cohorts[cohort]={'median_post_first_delta_s':median(diff),'slower_requests':sum(t>0 for t in diff)}
    return {'scope':'Same 910C DeepInfer cold 32K with validated ANY8 and ANY16. Request timings are client-clock observations.',
            'request_receipt_sha256':list(PIN),'matched_requests':len(base),
            'equal_free_outputs':sum(pred8[k]==pred16[k] for k in base),
            'same_input_last':left['last_request_sha256']==right['last_request_sha256'],
            'tails':{'ANY8':left,'ANY16':right},'cohorts':cohorts,
            'matched_last_requests':{key:{'ANY8':per_request(base,key),'ANY16':per_request(candidate,key),
                                          'same_free_output':pred8[key]==pred16[key]} for key in sorted(lasts)}}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('any8','any16','reader','timeline'):
        parser.add_argument(name,type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())),indent=2,allow_nan=False))
