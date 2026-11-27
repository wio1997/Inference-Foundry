"""Reuse accepted SQLite timestamp/concurrency contract on retained raw phases."""
from pathlib import Path
import csv,importlib.util,json,sys

def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def verify_phase(task_root,run,detail,phase,length):
 sys.path.insert(0,str(task_root))
 timing=module(task_root/'accept_completed_native_profiles.py','accepted_native_timestamp_contract')
 common_path=detail.with_name(detail.name.replace('_details.jsonl','.json'));common=json.loads(common_path.read_text())
 value=lambda key:float(str(common[key]['total']).split()[0])
 with common_path.with_suffix('.csv').open() as f:stats={x['Performance Parameters']:x for x in csv.DictReader(f)}
 measured={'duration_s':value('Benchmark Duration')/1000,'average_concurrency':value('Concurrency')}
 for label,key in [('TTFT','ttft_mean_ms'),('E2EL','e2el_mean_ms')]:
  cols=[x for x in stats[label] if x.lower() in {'mean','average'}];assert len(cols)==1
  raw=stats[label][cols[0]];assert raw.endswith(' ms');measured[key]=float(raw.split()[0])
 rows=[json.loads(x) for x in detail.read_text().splitlines() if x.strip()];endpoints=[];original=timing.load_times
 def observe(db,ref):
  t=original(db,ref);endpoints.append((t[0],t[-1]));return t
 timing.load_times=observe
 result=timing.timestamps(detail,rows,measured)
 boundaries=[json.loads(x) for x in (run/'phase_boundaries.jsonl').read_text().splitlines() if x.strip()]
 before=[x['wall_epoch_seconds'] for x in boundaries if x['input_tokens']==length and x['phase']==phase and x['stage']=='before_CLI'];after=[x['wall_epoch_seconds'] for x in boundaries if x['input_tokens']==length and x['phase']==phase and x['stage']=='after_CLI'];assert len(before)==len(after)==1 and before[0]<after[0]
 anchor=json.loads((run/'clock_anchor.json').read_text());offset=anchor['wall_epoch_seconds']-anchor['monotonic_seconds']
 first=min(x[0] for x in endpoints)+offset;last=max(x[1] for x in endpoints)+offset
 assert before[0]-.001<=first<=last<=after[0]+.001
 result.update(CLI_wall_seconds=after[0]-before[0],SQLite_first_request_wall=first,SQLite_last_request_wall=last,SQLite_contained_by_CLI_wall=True)
 return result
