"""Compare stock CSA2 and bounded SWA-only Prefill through the real entry."""

import argparse
import ast
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
from typing import Any

import torch


def load(path, enabled):
    source=ast.parse(path.read_text())
    names={"_csa2_attention","_window_visible_idxs","_cache_slots","_picked_row_mask",
           "_csa2_prefill_weighted_attention","_csa2_prefill_probabilities_",
           "_csa2_prefill_tile_rows","_csa2_local_swa_prefill"}
    env={"torch":torch,"Any":Any,"DsaMetadata":Any,"CSA2SharedRuntime":Any,
         "_ENABLE_PAGED_DECODE":False,"_ENABLE_LOCAL_SWA_PREFILL":enabled,
         "_get_layer_cache_tensor":lambda value,*_:value,
         "_ATTENTION_QUERY_TILE":256,"_SELECTED_PREFILL_QUERY_TILE":32,
         "_MIN_SELECTED_PREFILL_KEYS":65536,"_NEG_INF_FLOOR":-1e30,
         "_PREFILL_SCORE_TILE_ELEMENTS":1<<25}
    functions=[n for n in ast.walk(source) if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),"exec"),env)
    return env["_csa2_attention"]


def check(name, rows, history, base, candidate, device, use_sink):
    rng=torch.Generator().manual_seed(40976+rows)
    heads,width,window=16,512,128
    q_lengths=[rows,1]
    q=(torch.randn((rows+1,heads,width),generator=rng)*0.4).bfloat16().to(device)
    kv=(torch.randn((rows+1,width),generator=rng)*0.4).bfloat16().to(device)
    ring=(torch.randn((2,window,1,width),generator=rng)*0.4).bfloat16().to(device)
    ring_table=torch.tensor([[1],[0]],dtype=torch.int32,device=device)
    ctx=torch.tensor([history+rows,0],dtype=torch.int64,device=device)
    if history==0:
        ring.fill_(float("nan"))
    layer=SimpleNamespace(layer_id=0,mode=SimpleNamespace(compress_ratio=0),attn_sink_loaded=use_sink,
                          attn_sink=torch.zeros(heads,dtype=torch.float32,device=device))
    meta=SimpleNamespace(is_acl_graph=False,block_tables=ring_table)
    cache=SimpleNamespace(swa=ring)
    self=SimpleNamespace(sliding_window=window,_kv_caches=[cache],
                         _resolve_cache_mapping=lambda *_:SimpleNamespace(ori_cache_idx=0))
    shared=SimpleNamespace(key_cache=None)
    args=(self,q,kv,layer,meta,q_lengths,ctx,None,shared)
    old=lambda:base(*args)
    new=lambda:candidate(*args)
    original,after=old(),new()
    relative=(after.float()-original.float()).abs()
    finite=bool(torch.isfinite(after).all().cpu())
    max_abs=float(relative.max().cpu())
    assert finite and max_abs <= 0.001953125
    assert torch.equal(after[-1],original[-1])
    result={"case":name,"query_rows":rows,"history":history,"sink":use_sink,"finite":finite,
            "dummy_bitwise_equal":True,"bf16_exact":torch.equal(original,after),"max_abs":max_abs}
    print(json.dumps(result),flush=True)

    if device=="cpu":
        return
    del original, after, relative
    def measure(fn):
        fn()
        torch.npu.synchronize()
        before=torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        times=[]
        for _ in range(4):
            begin,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record()
            value=fn()
            end.record()
            torch.npu.synchronize()
            times.append(begin.elapsed_time(end))
            del value
        return {"median_ms":statistics.median(times),"peak_extra_bytes":torch.npu.max_memory_allocated()-before}
    result["original"],result["local_swa"]=measure(old),measure(new)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--npu",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
    control,variant=load(args.base,False),load(args.candidate,True)
    device="npu:0" if args.npu else "cpu"
    cases=[("initial_partial",513,0,False),("cached_partial",1025,1536,True)]
    if args.npu:
        cases.append(("real_prefill_chunk",8192,24576,True))
    for name,rows,history,sink in cases:
        check(name,rows,history,control,variant,device,sink)
