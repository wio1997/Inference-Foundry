"""Compare the retained native pages with the fused merge on a single 910C."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from statistics import median
import json
from pathlib import Path

import torch
import torch_npu


def load(name):
    path = Path(name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(rows, device):
    rng = torch.Generator().manual_seed(7101 + rows)
    query = (torch.randn((rows,64,512), generator=rng) * 0.1).to(device=device,dtype=torch.bfloat16)
    key = (torch.randn((16384,1,512), generator=rng) * 0.2).to(device=device,dtype=torch.bfloat16)
    indices = torch.randint(16384,(rows,640),generator=rng,dtype=torch.int32)
    indices[::17,0]=-1
    indices[::7,20:25]=indices[::7,42:43]
    indices=indices.to(device)
    lengths=torch.full((rows,),640,dtype=torch.int32,device=device)
    lengths[::3]=431
    lengths[::11]=0
    sink=torch.linspace(-8,3,64,dtype=torch.float32,device=device)
    return query,key,indices,512**-0.5,sink,lengths


def check(a,b):
    old,old_lse=a
    new,new_lse=b
    assert torch.equal(torch.isinf(old_lse),torch.isinf(new_lse))
    present=torch.isfinite(old_lse)
    torch.testing.assert_close(new_lse[present],old_lse[present],rtol=1.0e-5,atol=5.0e-5)
    torch.testing.assert_close(new.float(),old.float(),rtol=0.015625,atol=0.00390625)
    empty=~present.any(1)
    assert torch.count_nonzero(new[empty]).item()==0
    return {
        "max_output_abs":float((new.float()-old.float()).abs().max()),
        "max_finite_lse_abs":float((new_lse[present]-old_lse[present]).abs().max()),
        "bitwise_equal_output":bool(torch.equal(new,old)),
        "bitwise_equal_lse":bool(torch.equal(new_lse,old_lse)),
    }


def time_arms(ops):
    values=[[],[]]
    for i in (0,1,1,0):
        torch.npu.synchronize()
        start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(4):
            ops[i]()
        end.record()
        end.synchronize()
        values[i].append(start.elapsed_time(end)/4)
    memory=[]
    for op in ops:
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        resident=torch.npu.memory_allocated()
        op()
        torch.npu.synchronize()
        memory.append(torch.npu.max_memory_allocated()-resident)
    return dict(stream_ms=[median(x) for x in values],peak_bytes=memory,ABBA_stream_ms=values)


@torch.inference_mode()
def main():
    import vllm_ascend.vllm_ascend_C

    torch.set_num_threads(1)
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    a,b=load("original"),load("candidate")
    trials=[]
    for rows in (512,2048):
        args=inputs(rows,torch.device("npu",0))
        reversed_args=(args[0].flip(0),args[1],args[2].flip(0),args[3],None,args[5].flip(0))
        pairs=[check(a.prefill_packed_if_supported(*x),b.prefill_packed_if_supported(*x))
               for x in (args,reversed_args)]
        torch.npu.synchronize()
        calls=(lambda:a.prefill_packed_if_supported(*args),lambda:b.prefill_packed_if_supported(*args))
        stability=time_arms(calls)
        trials.append({"rows":rows,"with_sink_and_without_sink":pairs,**stability})
    print(json.dumps({"runtime_cases":trials,
                      "candidate_sha256":sha256(Path("candidate.py").read_bytes()).hexdigest(),
                      "scope":"A3 local Packed Prefill with the same native attention calls and an alternate merge."},indent=2))


if __name__=="__main__":
    main()
