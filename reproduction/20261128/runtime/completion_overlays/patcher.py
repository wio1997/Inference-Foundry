"""Publish native scheduler load after a completion and before sending its response."""
import ast
import hashlib
from pathlib import Path

SCHED_SHA='0a430b496feb9fb05b7031698e422740a00c4a11288f4168240deb75220b845b'
PROCESSOR_SHA='5d05e24ff44db1976ed1d60acd6176e2f44312107067a01de30f2ab028f89653'
CANDIDATE_METHOD = '''
    def publish_completion_snapshot(self, requests):
        """Report logical capacity before a finish response can trigger refill."""
        writer = self.load_snapshot_writer
        if writer is None or not any(r.finished() and not r.finished_output for r in requests):
            return
        try:
            current = self.running_batch.reqs
            live = sum(not request.finished() for request in current)
            snapshot = self.load_inquirer.get_loads()
            previous_running = snapshot.num_running_reqs
            snapshot.num_running_reqs = live
            writer.write(snapshot)
            path = os.environ.get('SGLANG_COMPLETION_SNAPSHOT_AUDIT')
            if path:
                import json
                with open(path, 'a') as output:
                    output.write(json.dumps({
                        'dp': snapshot.dp_rank, 'snapshot_time': snapshot.timestamp,
                        'previous_running': previous_running, 'live_running': live,
                        'waiting': snapshot.num_waiting_reqs,
                        'finished_in_response': sum(r.finished() and not r.finished_output for r in requests)
                    }, separators=(',', ':')) + '\\n')
        except Exception as error:
            logger.warning("completion load snapshot publish failed: %s", error)

'''

def locked(path,digest):
    source=path.read_bytes()
    assert hashlib.sha256(source).hexdigest()==digest,path
    return source.decode()

def patch_scheduler(text):
    tree=ast.parse(text)
    model,=(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Scheduler')
    assign,=(node for node in ast.walk(model) if isinstance(node,ast.Assign)
        and any(ast.unparse(target)=='self.batch_result_processor' for target in node.targets))
    assert isinstance(assign.value, ast.Call)
    assert ast.unparse(assign.value.func)=='SchedulerBatchResultProcessor'
    assert not any(key.arg=='completion_snapshot_callback' for key in assign.value.keywords)
    lines=text.splitlines(keepends=True)
    indent=' ' * (assign.col_offset+4)
    insert=[
        indent+'completion_snapshot_callback=(\n',
        indent+'    self.publish_completion_snapshot\n',
        indent+"    if os.environ.get('SGLANG_COMPLETION_SNAPSHOT_BEFORE_OUTPUT') == '1'\n",
        indent+'    and self.disaggregation_mode == DisaggregationMode.NULL\n',
        indent+'    else None\n',
        indent+'),\n',
    ]
    lines[assign.end_lineno-1:assign.end_lineno-1]=insert
    output=''.join(lines)
    needle='    def publish_load_snapshot(self, force: bool = False):'
    assert output.count(needle)==1 and 'DisaggregationMode.NULL' in text
    return output.replace(needle,CANDIDATE_METHOD+needle)

def patch_processor(text):
    field='    uocr_runtime: Optional[UocrSchedulerRuntime] = None'
    assert text.count(field)==1
    output=text.replace(field,field+'\n    completion_snapshot_callback: Optional[Callable[[List[Req]], None]] = None')
    call='        self.output_streamer.stream_output(reqs_still_in_batch, batch.return_logprob)'
    assert output.count(call)==1
    return output.replace(call,
'''        if self.completion_snapshot_callback is not None:
            self.completion_snapshot_callback(reqs_still_in_batch)
'''+call)

def install(sched,processor,out):
    sources={'scheduler.py':patch_scheduler(locked(sched,SCHED_SHA)),
             'batch_result_processor.py':patch_processor(locked(processor,PROCESSOR_SHA))}
    out.mkdir(exist_ok=True,parents=True)
    pins={}
    for name,body in sources.items():
        ast.parse(body,filename=name)
        target=out/name
        with target.open('x') as f:f.write(body)
        pins[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    return pins
