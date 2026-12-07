"""Compare real CSA2 decode entry points, including replay with changing page tables."""

import argparse
import ast
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
from typing import Any

import torch


def load_attention(path, selected):
    source = ast.parse(path.read_text())
    names = {
        "_csa2_attention", "_csa2_prefill_probabilities_", "_csa2_paged_decode",
        "_cache_slots", "_picked_row_mask", "_window_visible_idxs", "_gather_cache_rows",
    }
    methods = []
    for node in ast.walk(source):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            methods.append(node)
    env = {
        "torch": torch, "Any": Any, "DsaMetadata": Any, "CSA2SharedRuntime": Any,
        "_get_layer_cache_tensor": lambda tables, *args: tables,
        "_NEG_INF_FLOOR": -1e30, "_ATTENTION_QUERY_TILE": 256,
        "_ENABLE_PAGED_DECODE": selected,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), env)
    return env


def run_fixture(rows, capacity, device, base, candidate, graph_test):
    gen = torch.Generator().manual_seed(30541989 + capacity)
    width, heads, swa, block_size = 512, 16, 128, 128
    count = len(rows)
    sum_rows = sum(rows)
    page_count = (capacity+block_size-1)//block_size
    scales = (torch.randn(heads, generator=gen).float()*0.3).to(device)
    q = (torch.randn(sum_rows,heads,width,generator=gen)*0.4).bfloat16().to(device)
    kv = (torch.randn(sum_rows,width,generator=gen)*0.4).bfloat16().to(device)
    cache = torch.empty((page_count,block_size,1,width),dtype=torch.bfloat16)
    for part in cache.split(32):
        part.copy_(torch.randn(part.shape,generator=gen).mul_(0.3))
    cache = cache.to(device)
    tables = torch.stack([torch.randperm(page_count,generator=gen) for _ in rows]).to(device=device,dtype=torch.int32)
    ring = (torch.randn(count,128,1,width,generator=gen)*0.4).bfloat16().to(device)
    ring_table = torch.arange(count,dtype=torch.int32,device=device)[:,None]
    ctx = torch.tensor([2*capacity-11*i for i in range(count)],dtype=torch.int64,device=device)
    if count > 1:
        ctx[-1]=0
    indices = torch.randint(0,capacity,(count,max(rows),512),generator=gen).to(device)
    indices += torch.tensor([swa+x for x in rows],device=device)[:,None,None]
    indices[...,0]=0
    indices[...,1:3]=swa
    indices[...,3:9] = -1
    indices[...,9]=capacity+swa+9
    layer_cache = SimpleNamespace(swa=ring)
    metadata = SimpleNamespace(block_tables=ring_table, is_acl_graph=True)
    shared = SimpleNamespace(key_cache=cache, key_block_table=tables)
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=2), layer_id=0,
                            attn_sink_loaded=True, attn_sink=scales)
    base_obj = SimpleNamespace(sliding_window=swa,_kv_caches=[layer_cache],
                               _resolve_cache_mapping=lambda *args:SimpleNamespace(ori_cache_idx=0),
                               _committed_capacity=lambda *args:capacity,
                               _gather_cache_rows=base["_gather_cache_rows"])
    args = base_obj,q,kv,layer,metadata,rows,ctx,indices,shared
    left = lambda: base["_csa2_attention"](*args)
    right = lambda: candidate["_csa2_attention"](*args)

    def measure(a,b):
        error = (a.float()-b.float()).abs()
        return {"float_bf16_max_abs":float(error.max().cpu()),"exact":torch.equal(a,b),
                "zero_padded_rank":bool((a[-rows[-1]:]==b[-rows[-1]:]).all().cpu()) if count>1 else None,
                "finite":bool(torch.isfinite(b).all().cpu())}

    first = measure(left(),right())
    result = {"q_lens":rows,"compressed_capacity":capacity,"capture_safe_static_shapes":True,"eager":first}
    assert first["float_bf16_max_abs"]<=0.001953125 and first["finite"]

    if not graph_test:
        print(json.dumps(result),flush=True)
        return

    def timed(fn):
        fn()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        times=[]
        for _ in range(4):
            start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            out=fn()
            end.record()
            torch.npu.synchronize()
            times.append(start.elapsed_time(end))
            del out
        return {"median_ms":statistics.median(times),"peak_extra_bytes":torch.npu.max_memory_allocated()-before}

    result["original"] = timed(left)
    result["paged"] = timed(right)
    print(json.dumps(result), flush=True)

    g = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        right()
    stream.synchronize()
    with torch.npu.graph(g, stream=stream):
        captured = right()
    graph_cases=[]
    for change in range(2):
        if change:
            tables.copy_(tables.roll(3, dims=-1))
            indices.copy_(indices.roll(11, dims=-1))
            ctx.clamp_min_(1).sub_(1)
        g.replay()
        torch.npu.synchronize()
        replay = measure(left(),captured)
        graph_cases.append(replay)
        assert replay["float_bf16_max_abs"] <= 0.001953125 and replay["finite"]
    result["graph_replays"] = graph_cases
    print(json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--npu",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = load_attention(args.base,False)
    candidate = load_attention(args.candidate,True)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
        for rows,capacity in (([1,1],32768),([5,5],131072)):
            run_fixture(rows,capacity,"npu:0",base,candidate,True)
    else:
        run_fixture([1,5,5],1024,"cpu",base,candidate,False)


if __name__=="__main__":
    main()
