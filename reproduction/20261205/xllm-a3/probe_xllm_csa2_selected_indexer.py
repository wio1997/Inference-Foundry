"""Compare long candidate-only CSA2 reindexing with masked dense scoring."""

import ast
import json
from pathlib import Path
import statistics
import sys

import torch
import torch_npu


def load(path):
    pick = {"_selected_indexer_picks", "_indexer_score", "_indexer_prefill_tile_rows",
            "_picked_row_mask", "_expand_candidate_pool"}
    names = {"_INDEXER_QUERY_TILE", "_INDEXER_SCORE_TILE_ELEMENTS"}
    members = []
    for n in ast.parse(path.read_bytes()).body:
        if isinstance(n, ast.FunctionDef) and n.name in pick:
            members.append(n)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets):
            members.append(n)
    scope = {"torch": torch}
    exec(compile(ast.Module(body=members,type_ignores=[]), str(path), "exec"),scope)
    return scope


def timed(fn):
    values, peaks = [], []
    for _ in range(3):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        used = torch.npu.memory_allocated()
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        torch.npu.synchronize()
        values.append(a.elapsed_time(b))
        peaks.append(torch.npu.max_memory_allocated()-used)
        del out
    return {"median_ms":statistics.median(values),"samples_ms":values,"extra_peak_bytes":max(peaks)}


def canonical(row,capacity):
    sorted_row = torch.where(row >= 0, row, capacity + 4096).sort(dim=-1).values
    return torch.where(sorted_row > capacity + 640, -1, sorted_row)


def case(ref, candidate, rows, capacity):
    d="npu:0"
    dims, heads, block_size, topk, offset=128,32,8,512,640
    keys=torch.randn((capacity,dims),device=d,dtype=torch.bfloat16)
    query=torch.randn((rows,heads,dims),device=d,dtype=torch.bfloat16)
    weight=torch.randn((rows,heads),device=d,dtype=torch.bfloat16)
    query[2].zero_()
    p=torch.randperm(capacity // block_size,device=d)[:2048]
    pool=((p[None,:]+73*torch.arange(rows,device=d)[:,None])%(capacity//block_size)).to(torch.int32)
    pool[:,:2]=-1
    visible=torch.arange(capacity-rows,capacity,device=d)
    visible[0] = 0
    visible[1] = 4
    cols=torch.arange(capacity,device=d)
    dense_tile=ref["_indexer_prefill_tile_rows"](heads,capacity)
    t=min(4,dense_tile)

    def dense():
        results=[]
        for i in range(0,rows,dense_tile):
            sl=slice(i,i+dense_tile)
            score=ref["_indexer_score"](query[sl],keys,weight[sl],reuse_score=True)
            mask=ref["_expand_candidate_pool"](pool[sl],capacity,block_size)
            score.masked_fill_(~mask | (cols>=visible[sl,None]),-float("inf"))
            picks=torch.argsort(score,dim=-1,descending=True,stable=True)[...,:topk].sort(dim=-1).values
            results.append(torch.where(torch.isfinite(score.gather(-1,picks)),picks+offset,-1).to(torch.int32))
        return torch.cat(results)

    def sparse():
        results=[]
        for i in range(0,rows,t):
            sl=slice(i,i+t)
            results.append(candidate["_selected_indexer_picks"](
                query[sl],keys,weight[sl],pool[sl],visible[sl],block_size,topk,offset,
            ))
        return torch.cat(results)

    a,b=dense().cpu(),sparse().cpu()
    ax,bx=canonical(a,capacity),canonical(b,capacity)
    bad=int((ax!=bx).any(dim=-1).sum())
    assert bool(torch.equal(ax[:3],bx[:3])) and bad==0
    return {"rows":rows,"compressed_keys":capacity,"dense_tile":dense_tile,"selected_tile":t,
            "exact_valid_topk_sets":True,"rows_with_placement_only_difference":int((a!=b).any(dim=-1).sum()),
            "dense":timed(dense),"candidate":timed(sparse)}


if __name__=="__main__":
    root=Path(sys.argv[1])
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    torch.npu.manual_seed(55107)
    orig=load(root/"original.py")
    candidate=load(root/"candidate/xllm/python/attention/csa2_attention.py")
    key_lengths = tuple(map(int, sys.argv[2:])) or (65536, 131072, 262144)
    for key_length in key_lengths:
        print(json.dumps(case(orig, candidate, 256, key_length)), flush=True)
