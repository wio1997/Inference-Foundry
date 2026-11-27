"""Exercise the actual frozen constructor and snapshot transport without NPU access."""
import ast
import dataclasses
import enum
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

ROOT=Path(__file__).resolve().parent


def execute(nodes, values):
    code=ast.fix_missing_locations(ast.Module(
        body=[ast.parse('from __future__ import annotations').body[0],*nodes],
        type_ignores=[]))
    exec(compile(code,'<verified_source_excerpt>','exec'),values)


def actual_types():
    tree=ast.parse((ROOT/'load_snapshot.before.py').read_text())
    # The native SHM writer/reader and wire type use no SGLang runtime state.
    body=[node for node in tree.body if not isinstance(node,ast.ImportFrom)
          or (node.module!='__future__' and not node.module.startswith('sglang.'))]
    module=ModuleType('_load_snapshot_cpu_contract')
    sys.modules[module.__name__]=module
    execute(body,module.__dict__)
    return module


def processor_contract():
    tree=ast.parse((ROOT/'batch_result_processor.py').read_text())
    model,=(node for node in tree.body if isinstance(node,ast.ClassDef)
            and node.name=='SchedulerBatchResultProcessor')
    main,=(node for node in model.body if isinstance(node,ast.FunctionDef)
           and node.name=='process_batch_result_decode')
    calls=[]
    for i,node in enumerate(main.body):
        if ast.unparse(node).startswith('if self.completion_snapshot_callback is not None:'):
            calls=main.body[i:i+2]
            break
    assert len(calls)==2 and ast.unparse(calls[1]).startswith('self.output_streamer.stream_output')
    assert any('req.update_finish_state(' in ast.unparse(node) for node in main.body[:i])
    assert any(ast.unparse(node)=='self.token_to_kv_pool_allocator.free_group_end()' for node in main.body[i+2:])
    model.body=[node for node in model.body if isinstance(node,ast.AnnAssign)]
    module=ModuleType('_processor_cpu_contract')
    sys.modules[module.__name__]=module
    module.dataclass=dataclasses.dataclass
    execute([model],module.__dict__)
    return module.SchedulerBatchResultProcessor,calls


def scheduler_contract(processor):
    tree=ast.parse((ROOT/'scheduler.py').read_text())
    model,=(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='Scheduler')
    names={'init_batch_result_processor','publish_completion_snapshot'}
    ns={'os':os,'logging':logging,'logger':logging.getLogger(__name__),
        'SchedulerBatchResultProcessor':processor,
        'SchedulerLogprobResultProcessor':lambda **kwargs: kwargs,
        'DisaggregationMode':enum.Enum('DisaggregationMode','NULL PREFILL')}
    selected=[node for node in model.body if isinstance(node,ast.FunctionDef) and node.name in names]
    ctor=next(node for node in selected if node.name=='init_batch_result_processor')
    values={node.attr:object() for node in ast.walk(ctor)
            if isinstance(node,ast.Attribute) and ast.unparse(node.value)=='self'}
    execute(selected,ns)
    return SimpleNamespace(**values),ns


def main():
    native=actual_types()
    processor,stream=processor_contract()
    assert processor.__dataclass_params__.frozen and hasattr(processor,'__slots__')
    assert inspect.signature(processor).parameters['completion_snapshot_callback'].default is None
    runtime,ns=scheduler_contract(processor)
    runtime.publish_completion_snapshot=ns['publish_completion_snapshot'].__get__(runtime)
    runtime.disaggregation_mode=ns['DisaggregationMode'].NULL
    enabled='SGLANG_COMPLETION_SNAPSHOT_BEFORE_OUTPUT'
    os.environ.pop(enabled,None)
    ns['init_batch_result_processor'](runtime)
    assert runtime.batch_result_processor.completion_snapshot_callback is None
    os.environ[enabled]='1'
    runtime.disaggregation_mode=ns['DisaggregationMode'].PREFILL
    ns['init_batch_result_processor'](runtime)
    assert runtime.batch_result_processor.completion_snapshot_callback is None
    runtime.disaggregation_mode=ns['DisaggregationMode'].NULL

    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        shm=str(Path(scratch)/'snapshot.shm')
        audit=Path(scratch)/'publication.jsonl'
        os.environ['SGLANG_COMPLETION_SNAPSHOT_AUDIT']=str(audit)
        writer=native.ShmLoadSnapshotWriter(shm,dp_size=4,dp_rank=1)
        reader=native.ShmLoadSnapshotReader(shm,dp_size=4)
        runtime.load_snapshot_writer=writer
        sample=native.LoadSnapshot(dp_rank=1,timestamp=time.time(),num_running_reqs=4,
                                   num_waiting_reqs=0,max_running_requests=4,num_used_tokens=42)
        runtime.load_inquirer=SimpleNamespace(get_loads=lambda: sample)
        runtime.running_batch=SimpleNamespace(reqs=[
            SimpleNamespace(finished=lambda: False,finished_output=False),
            SimpleNamespace(finished=lambda: False,finished_output=False),
            SimpleNamespace(finished=lambda: False,finished_output=False),
            SimpleNamespace(finished=lambda: True,finished_output=False),
        ])
        finished=runtime.running_batch.reqs[-1]
        calls=[]
        def output_stream(reqs, return_logprob):
            # The real SHM reader must observe the new count by this point.
            arrived,=(slot for slot in reader.read_all() if slot.dp_rank==1)
            assert arrived.timestamp==sample.timestamp and arrived.num_running_reqs==3
            assert arrived.num_waiting_reqs==0 and arrived.num_used_tokens==42
            assert reqs==[finished] and return_logprob is False
            finished.finished_output=True
            calls.append('streamed')
        runtime.output_streamer=SimpleNamespace(stream_output=output_stream)
        ns['init_batch_result_processor'](runtime)
        saved=runtime.batch_result_processor.completion_snapshot_callback
        assert saved==runtime.publish_completion_snapshot
        saved(runtime.running_batch.reqs[:3])
        assert not audit.exists()
        execute(stream,{'self':runtime.batch_result_processor,'reqs_still_in_batch':[finished],
                        'batch':SimpleNamespace(return_logprob=False)})
        joined=json.loads(audit.read_text())
        assert calls==['streamed'] and joined=={'dp':1,'snapshot_time':sample.timestamp,
            'previous_running':4,'live_running':3,'waiting':0,'finished_in_response':1}
        saved([finished])
        assert len(audit.read_text().splitlines())==1
        reader.close()
        writer.close()

    print(json.dumps({'frozen_processor_constructed':True,'flag_off_and_pd_disabled':True,
                      'real_shm_roundtrip_before_output':True,'noncompletion_and_repeat_suppressed':True,
                      'npu_workload':False,'runtime':sys.version.split()[0]}))

if __name__=='__main__':
    main()
