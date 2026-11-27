"""Read accepted AISBench .npy SQLite timestamps with the Python standard library."""
from pathlib import Path
import argparse,ast,csv,datetime,hashlib,json,re,sqlite3,statistics,struct

def load_times(db,ident):
    row=db.execute('select arr_blob from numpy_store where id=?',(ident,)).fetchone();assert row
    raw=row[0];assert raw[:6]==b'\x93NUMPY'
    size_bytes=2 if raw[6]==1 else 4;start=8+size_bytes
    length=int.from_bytes(raw[8:start],'little');meta=ast.literal_eval(raw[start:start+length].decode().strip())
    assert meta['descr']=='<f8' and not meta['fortran_order'] and len(meta['shape'])==1
    data=raw[start+length:];assert len(data)==meta['shape'][0]*8
    vals=struct.unpack('<'+'d'*meta['shape'][0],data);assert len(vals)>=2
    assert all(b>=a for a,b in zip(vals,vals[1:]));return vals

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase_dir',type=Path);parser.add_argument('--snapshot',type=Path,required=True);args=parser.parse_args()
    phase=args.phase_dir;out=phase/'timeline_analysis';out.mkdir(exist_ok=True)
    details=list(phase.rglob('*_details.jsonl'));assert len(details)==1;detail=details[0]
    rows=[json.loads(line) for line in detail.read_text().splitlines() if line.strip()]
    assert len(rows) in (16,32) and all(x['success'] and x['output_tokens']==1024 for x in rows)
    anchor=json.loads((args.snapshot/'manifest.json').read_text())['clock_anchor'];offset=anchor['wall_epoch_seconds']-anchor['monotonic_seconds']
    request_rows=[];times_by_id={};all_gaps=[];databases={}
    for row in rows:
        ref=row['time_points'];ref=ast.literal_eval(ref) if isinstance(ref,str) else ref
        dbpath=detail.parent/'db_data'/row['db_name']
        if dbpath not in databases:databases[dbpath]=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True)
        times=load_times(databases[dbpath],ref['__db_ref__']);times_by_id[row['id']]=times
        gaps=[b-a for a,b in zip(times[1:],times[2:])]
        all_gaps.extend((a+offset,b+offset) for a,b in zip(times[1:],times[2:]))
        request_rows.append({'id':row['id'],'start_mono':times[0],'first_token_mono':times[1],'end_mono':times[-1],'start_UTC':datetime.datetime.fromtimestamp(times[0]+offset,datetime.timezone.utc).isoformat(),'ttft_s':times[1]-times[0],'e2el_s':times[-1]-times[0],'decode_s':times[-1]-times[1],'stream_intervals':len(gaps),'max_stream_gap_s':max(gaps,default=0),'sum_stream_gaps_gt1s':sum(x for x in gaps if x>1)})
    start=min(x['start_mono'] for x in request_rows);end=max(x['end_mono'] for x in request_rows)
    # Clock namespace sanity: actual requests follow this AISBench experiment directory.
    experiment=detail.parent.parent.parent.name
    folder_time=datetime.datetime.strptime(experiment,'%Y%m%d_%H%M%S').replace(tzinfo=datetime.timezone.utc).timestamp()
    assert -2<start+offset-folder_time<120,(start+offset,folder_time)
    prefills=[];decodes=[]
    regex=re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+ PID\d+\] (Prefill|Decode) batch, (.*)')
    for line in (args.snapshot/'server.log').read_text(errors='replace').splitlines():
        match=regex.match(line)
        if not match:continue
        epoch=datetime.datetime.strptime(match[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=datetime.timezone.utc).timestamp()
        if not start+offset-1<=epoch<=end+offset+1:continue
        record={'wall_s':epoch,'relative_s':epoch-offset-start,'dp':int(match[2]),'message':match[4]}
        if match[3]=='Prefill':
            token=re.search(r'#new-token: (\d+)',match[4]);record['new_tokens']=int(token[1]) if token else None;prefills.append(record)
        else:decodes.append(record)
    common=json.loads(detail.with_name(detail.name.replace('_details.jsonl','.json')).read_text())
    duration=float(common['Benchmark Duration']['total'].split()[0])/1000
    assert abs(end-start-duration)<0.01,(end-start,duration)
    prefill_seconds={int(x['wall_s']) for x in prefills}
    long_gaps=[(a,b) for a,b in all_gaps if b-a>1]
    overlapping=[(a,b) for a,b in long_gaps if any(int(a)-1<=s<=int(b)+1 for s in prefill_seconds)]
    summary={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'requests':len(rows),'input_tokens':rows[0]['input_tokens'],'duration_s':duration,'mean_TTFT_s':statistics.mean(x['ttft_s'] for x in request_rows),'mean_E2EL_s':statistics.mean(x['e2el_s'] for x in request_rows),'mean_decode_wall_s':statistics.mean(x['decode_s'] for x in request_rows),'mean_sum_stream_gaps_gt1s':statistics.mean(x['sum_stream_gaps_gt1s'] for x in request_rows),'max_stream_gap_s':max(x['max_stream_gap_s'] for x in request_rows),'long_gap_count_gt1s':len(long_gaps),'long_gaps_with_prefill_log_in_same_interval':len(overlapping),'prefill_log_records':len(prefills),'logged_prefill_tokens':sum(x['new_tokens'] or 0 for x in prefills),'expected_input_tokens':sum(x['input_tokens'] for x in rows),'decode_log_records':len(decodes),'requests_still_decoding_at_first_new_prefill_after_30s':None,'scope':'Existing HTTP stream timing plus coarse1s scheduler logs; overlap is correlation, not causal or removable-wall proof','evidence':{'details_sha256':hashlib.sha256(detail.read_bytes()).hexdigest(),'snapshot':str(args.snapshot),'clock_anchor':anchor}}
    for event in prefills:
        if event['relative_s']>30:
            t=event['wall_s']-offset;active=[x['id'] for x in request_rows if x['first_token_mono']<t<x['end_mono']]
            certainly_active=[x['id'] for x in request_rows if x['first_token_mono']<t-1 and x['end_mono']>t+1]
            possibly_active=[x['id'] for x in request_rows if x['first_token_mono']<t+1 and x['end_mono']>t-1]
            summary['requests_still_decoding_at_first_new_prefill_after_30s']={'coarse_time_s':t-start,'clock_log_resolution_s':1,'count_lower':len(certainly_active),'count_upper':len(possibly_active),'caution':'Log timestamps truncate subsecond precision; request completion/refill can occur inside this1s interval.'};break
    with (out/'request_timeline.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(request_rows[0]));writer.writeheader();writer.writerows(sorted(request_rows,key=lambda x:x['id']))
    (out/'prefill_decode_events.json').write_text(json.dumps({'prefills':prefills,'decodes':decodes},indent=2)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
