"""Check the actual wide48 owner-count and dispatch functions on one EP16 node."""

import argparse
import ast
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from probe_fuseep_3072 import (
    CASES, EP, FANOUT, HIDDEN, LOCAL_EXPERTS, exact_distribution, route, weights
)


SOURCE_SHA = "8ef957f95c54dcc854126ecac677241b2f6465b43f30722cc8c17bf93d57105e"
OWNER_COUNT_SHA = "38958d7e808aeb14883a7b28026c0743f5866cff8f244293a82efec208940484"
BASE_CAPACITY = 196608


def source_functions(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("The production wide48 route implementation differs from its launch proof")
    select = {"_wide_dispatch_shape","_run_wide_prefill","histogram_group"}
    wanted = [node for node in ast.parse(raw).body if isinstance(node,ast.FunctionDef) and node.name in select]
    assert len(wanted) == len(select)
    scope = {"torch":torch,"__name__":__name__,"_WIDE_UNSPLIT_OWNER_LIMIT":32768,
             "_wide_reported":set(),"_histogram_groups":{}}
    exec(compile(ast.Module(body=wanted,type_ignores=[]),path.as_posix(),"exec"),scope)
    return scope


def compare(source, device, rank, comm, case):
    rows, senders, distribution = CASES[case]
    assert rows == 3072
    scope = source_functions(source)
    observe = scope["_wide_dispatch_shape"]
    marks = []

    def record(received, config, limit):
        selected = observe(received,config,limit)
        marks.append((list(received),list(selected)))
        return selected

    scope["_wide_dispatch_shape"] = record
    choices = scope["_run_wide_prefill"]
    route_ids = [route(sender,rows,senders,distribution) for sender in range(EP)]
    edges = [exact_distribution(route_ids,0,2048),exact_distribution(route_ids,2048,3072)]
    overall = int((edges[0][0].sum(1)+edges[1][0].sum(1)).max())
    expected_decision = [overall] if overall <= 32768 else [e[1] for e in edges]
    expected_receive = [overall,edges[0][1],edges[1][1],0]
    has_rows = rank < senders
    count = rows if has_rows else 0
    local = torch.arange(count,dtype=torch.int32,device=device)[:,None]
    col = torch.arange(HIDDEN,dtype=torch.int32,device=device)[None,:]
    x = (((local*3+col*(rank+7))%31-15).to(torch.bfloat16)/16).contiguous()
    ids = route_ids[rank].to(device)
    probs = ((torch.arange(1,FANOUT+1,dtype=torch.float32,device=device)/21).repeat(count,1))
    active = torch.ones((count,),dtype=torch.bool,device=device)
    w1,w2,s1,s2 = weights(rank,device)
    layer = SimpleNamespace(layer_id=19,w13_weight=w1[0],w2_weight=w2[0],
                            w13_weight_scale=s1[0],w2_weight_scale=s2[0])
    out = torch.zeros_like(x)
    observed = torch.empty(LOCAL_EXPERTS,dtype=torch.int32,device=device)
    expert_slices = (slice(None),) if len(expected_decision)==1 else (slice(0,2048),slice(2048,None))

    def reference():
        for part,capacity in zip(expert_slices,expected_decision):
            if has_rows:
                inp,which,scale,mask,dest = x[part],ids[part],probs[part],active[part],out[part]
            else:
                inp = x.new_zeros((1,HIDDEN))
                which,scale = ids.new_zeros((1,6)),probs.new_zeros((1,6))
                mask = active.new_zeros((1,))
                dest = torch.zeros_like(inp)
            torch.ops.sglang_dsv41_fused.dispatch(
                inp,w1,w2,which,s1,s2,scale,comm,capacity,10.0,EP,mask,dest,observed,
            )
        return out

    def actual():
        return choices(layer,x,ids,probs,active,dist.group.WORLD,comm,BASE_CAPACITY)

    dist.barrier()
    actual_out = actual()
    torch.npu.synchronize()
    assert marks == [(expected_receive,expected_decision)]
    dist.barrier()
    expected = reference()
    torch.npu.synchronize()
    assert actual_out.shape == expected.shape
    same_storage = torch.equal(actual_out.contiguous().view(torch.int16),expected.contiguous().view(torch.int16))
    assert same_storage
    measure = {"runtime_counts_and_dispatch":[],"precounted_dispatch":[]}
    arms = {"runtime_counts_and_dispatch":actual,"precounted_dispatch":reference}
    for index in range(8):
        for name in tuple(arms)[::(-1 if index & 1 else 1)]:
            dist.barrier()
            torch.npu.synchronize()
            begin = perf_counter_ns()
            arms[name]()
            torch.npu.synchronize()
            measure[name].append((perf_counter_ns()-begin)/1e6)
    assert len(marks) == 9 and all(m == (expected_receive,expected_decision) for m in marks)
    return {
        "rank":rank,"rows":count,"max_local_call_rows":rows,"active_sender_ranks":senders,
        "distribution":distribution,"runtime_received":marks[0][0],"runtime_dispatch":[*marks[0][1]],
        "device_storage_bits_equal_to_precounted":same_storage,
        "synchronized_host_ms":measure,
        "host_median_ms":{arm:median(times) for arm,times in measure.items()},
    }


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("binding","provider","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--case",type=int,choices=(1,2),required=True)
    a=p.parse_args()
    rank=int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == EP and torch.npu.device_count() == EP
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format=True
    device=torch.device("npu",rank)
    path=Path(__file__).resolve().parent
    assert sha256((path/"fuseep_owner_counts.py").read_bytes()).hexdigest()==OWNER_COUNT_SHA
    torch.ops.load_library(str(a.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve()==a.provider.resolve()
    dist.init_process_group("hccl",timeout=timedelta(seconds=150))
    try:
        comm=dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        with torch.inference_mode():
            result=compare(path/"production_fuseep_dsv41.py",device,rank,comm,a.case)
        result.update(source_sha256=SOURCE_SHA,owner_counts_sha256=OWNER_COUNT_SHA,
                      binding_sha256=sha256(a.binding.read_bytes()).hexdigest(),torch_npu=torch_npu.__version__)
        name=a.output/f"case-{a.case}-rank-{rank:02d}.json"
        tmp=name.with_suffix(".json.next")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(name)
        dist.barrier()
    finally:
        dist.destroy_process_group()
