"""One real A3 QLI long-context component fixture for separate provider processes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def main():
    import torch
    import torch_npu
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend
    from a3_donor_bindings_g4 import make_bindings
    from qli_query_rows import plan_query_rows, build_local_qli_metadata, call_local_qli

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',choices=('stock','direct'),required=True)
    a=p.parse_args()
    assert not a.output.exists()
    assert torch.npu.device_count()==1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    init_npu_backend()
    torch.npu.set_per_process_memory_fraction(0.03,0)
    dev=torch.device('npu',0)
    make=make_bindings()
    rows=2048
    # Rank 0's causal end for the observed 8192-row chunk at global end 221184.
    local_end=221184-8192+2048
    plan=plan_query_rows(rows,local_end,0,1,1)
    meta=build_local_qli_metadata(make,plan,dev)
    pages=(221184+127)//128
    gen=torch.Generator(device='cpu').manual_seed(55081)
    key=torch.randint(-127,128,(pages,128,1,128),dtype=torch.int8,generator=gen).to(dev)
    ks=torch.full((pages,128,1,1),0.022,dtype=torch.float16,device=dev)
    table=torch.arange(pages,dtype=torch.int32,device=dev).view(1,-1)

    def query():
        q=torch.randint(-120,121,(rows,32,128),dtype=torch.int8,generator=gen).to(dev)
        qs=torch.full((rows,32),0.018,dtype=torch.float16,device=dev)
        weights=(torch.randn((rows,32),generator=gen,dtype=torch.float32)*0.04).to(torch.float16).to(dev)
        return q,qs,weights

    def call(q,mode,cand=None):
        return call_local_qli(make,plan,*q,key,ks,table,meta,mode=mode,candidates=cand,
                              candidate_blocks=2048,candidate_block_size=8,topk=512)

    q1,q2=query(),query()
    producer,candidates=call(q1,1)
    assert candidates.shape==(rows,1,2048) and candidates.dtype==torch.int32
    picked,_=call(q2,2,candidates)
    control,_=call(q2,3)
    def fingerprint(x):
        assert x.dtype==torch.int32
        return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()

    indices={name:fingerprint(x) for name,x in [('producer',producer),('candidates',candidates),
                                                ('mode2',picked),('mode3',control)]}
    for _ in range(3):hold=call(q2,2,candidates)
    torch.npu.synchronize()
    times=[]
    for _ in range(8):
        start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        start.record()
        hold=call(q2,2,candidates)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    result={'variant':a.variant,'query_local_shape':[rows,32,128],'global_end':221184,
            'causal_k_end':local_end,'device':torch.npu.get_device_name(0),'index_sha256':indices,
            'mode2_device_ms':times,'mode2_median_ms':median(times),
            'scope':'A3 local synthetic Q/K with actual traced geometry, real producer candidate IDs, '
                    'no model, collectives or throughput claim.'}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
