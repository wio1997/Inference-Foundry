import hashlib,json,math,runpy,sys
from pathlib import Path
from statistics import median

control,candidate,tools=map(Path,sys.argv[1:]); source=control/'arm'; target=candidate/'arm'
runs=[Path((d/'active-run.path').read_text().strip()) for d in (source,target)]
qa=[json.loads(p.read_bytes()) for p in (control/'native-cold64.json',candidate/'native-cold64.json')]
assert qa[0]['fixed_answer_quality']==qa[1]['fixed_answer_quality']
read=runpy.run_path(str(tools/'audit_cann93_cold32_stream_tail.py'))['read_streams']; measure=runpy.run_path(str(tools/'audit_cold256_burst_reference.py'))['phase_seconds']
streams=[]; arms=[]
for p,receipt in zip(runs,qa):
 root=p.parent.parent; load=runpy.run_path(str(root/'aisbench-tools/analyze_stream_timeline.py'))['load_times']; root=p/'aisbench'; raw=(root/'formal_65536_validated.json').read_bytes()
 formal=json.loads(raw); q=formal['request']; matched=next(q for q in receipt['phases'] if q['phase']=='formal')
 assert matched['accepted_request_receipt_sha256']==hashlib.sha256(raw).hexdigest()
 assert (q['input_tokens'],q['successful'],q['output_tokens'],q['max_concurrency'])==(65536,32,1024,16)
 assert q['exact_actual_inputs_match_shared_dataset'] and formal['steady_activity_passed']
 assert all(not row['steady_activity']['observed_activity'] for row in receipt['phases'])
 data=read(root,q,load); phases=measure(data.values()); wall=sum(phases.values()); assert math.isclose(32768/wall,matched['output_tokens_per_s'],abs_tol=.0001)
 streams.append(data); arms.append({'tps':32768/wall,'wall_seconds':wall,'phases_seconds':phases,'accepted_formal_sha256':hashlib.sha256(raw).hexdigest(),'latency_ms':{k:formal['aisbench'][k] for k in ('ttft_mean_ms','ttft_p99_ms','tpot_mean_ms','tpot_p99_ms')}})
a,b=streams; assert a.keys()==b.keys() and len(a)==32
first_a=set(sorted(a,key=lambda k:a[k][0])[:16]); first_b=set(sorted(b,key=lambda k:b[k][0])[:16]); shared=first_a&first_b
phase_delta={k:v-arms[0]['phases_seconds'][k] for k,v in arms[1]['phases_seconds'].items()}
q=qa[1]['fixed_answer_quality'][0]; assert (q['fixed_answer_exact'],q['short_positive_controls_exact'])==(16,2)
print(json.dumps({'scope':'Same primary 910C, fixed ANY8 and slot-vote, only same-stream invariant plan and fixed tensor reuse changed on the selected direct-gather runtime. One sequential matched comparison.','control':arms[0],'candidate':arms[1],'relative_tps_percent':(arms[1]['tps']/arms[0]['tps']-1)*100,'same_host_vllm_tps':222.2638891950152,'matched_first_wave_requests':len(shared),'matched_requests':32,'first_wave_ttft_median_delta_s':median((b[k][1]-b[k][0])-(a[k][1]-a[k][0]) for k in shared),'post_first_median_delta_s':median((b[k][-1]-b[k][1])-(a[k][-1]-a[k][1]) for k in a),'candidate_minus_control_phases_seconds':phase_delta,'quality':q},indent=2))
