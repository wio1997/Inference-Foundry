"""Compare cold 32K ANY8 and ANY12 under identical explicit NPU injection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def qualified(stage, label, reader, load_times):
    assert (stage/'candidate.exit').read_text().strip() == '0'
    run = Path((stage/'arm/active-run.path').read_text().strip()).resolve(strict=True)
    independent = (stage/f'{label}-sqlite.json').read_bytes()
    result = json.loads(independent)
    assert result['engine']=='deepinfer'
    assert {r['phase']:r['valid_requests'] for r in result['phases']} == {'warmup':16,'formal':32}
    assert all(r['input_tokens']==32768 and r['output_tokens_per_request']==1024 and
               not r['steady_activity']['observed_activity'] for r in result['phases'])
    root = run/'aisbench'
    native = json.loads((root/'formal_32768_validated.json').read_bytes())
    assert native['steady_activity_passed']
    traces = reader(root,native['request'],load_times)
    quality = (run/'fixed-answer-32768.json').read_bytes()
    assert all(item['exact_rendered_answer'] for k in ('cases','short_controls') for item in json.loads(quality)[k])
    return traces, {'metrics':{k:native['aisbench'][k] for k in (
                'aggregate_output_tokens_per_s','ttft_mean_ms','ttft_p99_ms','tpot_mean_ms','tpot_p99_ms')},
                    'independent_receipt_sha256':sha256(independent).hexdigest(),
                    'quality_sha256':sha256(quality).hexdigest()}


def compare(any8, any12, reader, timeline, tail_reader):
    old,new=((stage/'arm/launch.sh').read_bytes() for stage in (any8,any12))
    anchor=b'export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8'
    assert old.count(anchor)==1 and old.replace(anchor,anchor[:-1]+b'12',1)==new
    assert b'--runtime runc' in old and b'--max-num-batched-tokens 8192' in old
    read=run_path(str(reader))['read_streams']
    load=run_path(str(timeline))['load_times']
    tail=run_path(str(tail_reader))['tail']
    pairs={}
    for role,stage,label in (('ANY8',any8,'cold32-any8-runc'),('ANY12',any12,'cold32-any12')):
        t,data=qualified(stage,label,read,load)
        data['tail']=tail(t)
        pairs[role]=t,data
    a,base=pairs['ANY8']
    b,candidate=pairs['ANY12']
    assert a.keys()==b.keys() and len(a)==32
    assert base['quality_sha256']==candidate['quality_sha256']
    return {'scope':'Same host, source, NPU binding and frozen cold 32K requests. ANY interval is the only launch difference.',
            'matched_requests':len(a),'ANY8':base,'ANY12':candidate,
            'percent_change':{k: (candidate['metrics'][k]/value-1)*100 for k,value in base['metrics'].items()}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('any8','any12','reader','timeline','tail_reader'):
        parser.add_argument(name,type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())),indent=2,allow_nan=False))
