"""Verify only terminal AISBench phases; preserve raw evidence and actual input identity."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,math

def validate_request_phase(task_root,run,detail,phase,length,count):
 rows=[json.loads(line) for line in detail.read_text().splitlines() if line.strip()]
 assert len(rows)==count
 assert all(row['success'] is True and row['input_tokens']==length and row['output_tokens']==1024 for row in rows)
 expected=[json.loads(line)['question'] for line in (task_root/f'datasets/{phase}_input_{length}.jsonl').read_text().splitlines() if line.strip()]
 assert len(expected)==count and sorted(row['input'] for row in rows)==sorted(expected),'Actual request inputs differ from shared exact dataset'
 common=detail.with_name(detail.name.replace('_details.jsonl','.json'));d=json.loads(common.read_text())
 def metric(k):
  assert set(d[k])=={'total'}
  value=float(str(d[k]['total']).split()[0]);assert math.isfinite(value)
  return value
 assert metric('Total Requests')==metric('Success Requests')==count and metric('Failed Requests')==0
 assert metric('Max Concurrency')==16 and metric('Total Input Tokens')==count*length and metric('Total Generated Tokens')==count*1024
 duration=metric('Benchmark Duration')/1000;assert duration>0
 assert math.isclose(metric('Output Token Throughput'),count*1024/duration,rel_tol=1e-6,abs_tol=.001)
 return {'input_tokens':length,'phase':phase,'successful':count,'output_tokens':1024,'max_concurrency':16,'exact_actual_inputs_match_shared_dataset':True,'details':str(detail.relative_to(run)),'details_sha256':hashlib.sha256(detail.read_bytes()).hexdigest(),'duration_s':duration,'output_tokens_per_s':metric('Output Token Throughput')}
