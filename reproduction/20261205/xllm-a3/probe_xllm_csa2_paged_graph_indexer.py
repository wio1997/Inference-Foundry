"""Check packed source candidates and direct paged consumer in xLLM graph mode."""

import argparse
import ast
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
from typing import Any

import torch


def bind(path, enabled):
    tree = ast.parse(path.read_text())
    functions = {
        "_run_indexer", "_gather_cache_rows", "_cache_slots", "_indexer_score",
        "_select_candidate_blocks", "_selected_indexer_picks", "_indexer_prefill_tile_rows",
        "_expand_candidate_pool", "_picked_row_mask",
    }
    env = {
        "torch":torch, "Any":Any, "DsaMetadata":Any, "Csa2LayerContext":Any, "CSA2SharedRuntime":Any,
        "_ENABLE_SELECTED_INDEXER":False, "_ENABLE_PAGED_GRAPH_INDEXER":enabled,
        "apply_interleaved_rope":lambda tensor, *_:tensor,
        "fp4_act_qdq_e8m0":lambda tensor, _:tensor,
    }
    body = []
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name in functions:
            node.decorator_list = []
            body.append(node)
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key = node.targets[0].id
            if key.startswith("_INDEXER_") or key.startswith("_SELECTED_INDEXER_"):
                body.append(node)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),"exec"),env)
    return env


def run(base, candidate, device, graph, cap=131072):
    heads, width, q_width, pagesize = 32,128,5,128
    gen = torch.Generator().manual_seed(311206)
    count = 2
    q = torch.randn((count*q_width,heads,width),generator=gen).mul_(.4).bfloat16().to(device)
    q[0].zero_()
    weight = torch.randn((count*q_width,heads),generator=gen).float().mul_(.3).to(device)
    values = torch.randn((cap//pagesize,pagesize,1,width),generator=gen).mul_(.25).bfloat16().to(device)
    table = torch.stack([torch.randperm(cap//pagesize,generator=gen) for _ in range(count)]).to(device=device,dtype=torch.int32)
    ctx = torch.tensor([cap,0],device=device,dtype=torch.int64)
    positions = torch.cat((torch.arange(cap-q_width,cap),torch.arange(q_width))).to(device)
    context = SimpleNamespace(qr=q,x=weight,positions=positions,cos_sin_cache=None)
    source = SimpleNamespace(layer_id=20,indexer_query=lambda x:x,indexer_weights=lambda x:x)
    consumer = SimpleNamespace(layer_id=21,indexer_query=lambda x:x,indexer_weights=lambda x:-x)
    meta = SimpleNamespace(is_acl_graph=True)
    q_lens = [q_width,q_width]

    def caller(env):
        cache_reads = []
        def gather(cache, page_table, seq, rows):
            cache_reads.append(rows.numel())
            return env["_gather_cache_rows"](cache,page_table,seq,rows)
        obj = SimpleNamespace(candidate_source_layer_id=20, sliding_window=128, candidate_block_size=8,
                              candidate_topk_blocks=2048,index_topk=512,_gather_cache_rows=gather,
                              _committed_capacity=lambda *args:cap)
        shared = SimpleNamespace(compress_ratio=1,index_cache=values,index_block_table=table,candidates=None)
        def call(layer):
            return env["_run_indexer"](obj,layer,context,meta,q_lens,ctx,shared)
        return call,cache_reads

    left, dense_reads = caller(base)
    right, paged_reads = caller(candidate)
    base_src = left(source)
    true_src = right(source)
    same_source = torch.equal(base_src,true_src)
    dense_reads.clear()
    paged_reads.clear()

    def compare():
        expected,trial = left(consumer),right(consumer)
        same=torch.equal(expected,trial)
        return {"same_indices":same,"changed_index_count":int((expected!=trial).sum().cpu()),
                "empty_dummy":bool((trial[1]==-1).all().cpu())}
    checked=compare()
    result={"graph_capacity":cap,"q_width":q_width,"source_same":same_source,
            "selected":checked,"full_cache_rows_control":sum(dense_reads),
            "full_cache_rows_candidate":sum(paged_reads)}
    print(json.dumps(result),flush=True)
    assert same_source and checked["same_indices"] and checked["empty_dummy"] and not paged_reads
    if not graph:
        return

    def measure(run):
        run(consumer)
        torch.npu.synchronize()
        before=torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        samples=[]
        for _ in range(4):
            start,end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            output=run(consumer)
            end.record()
            torch.npu.synchronize()
            samples.append(start.elapsed_time(end))
            del output
        return {"median_ms":statistics.median(samples),"peak_extra_bytes":torch.npu.max_memory_allocated()-before}
    result["dense_consumer"]=measure(left)
    result["paged_consumer"]=measure(right)
    print(json.dumps(result),flush=True)

    g=torch.npu.NPUGraph()
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        right(source)
        right(consumer)
    stream.synchronize()
    with torch.npu.graph(g,stream=stream):
        right(source)
        result_indices=right(consumer)
    checkpoints=[]
    for turn in range(2):
        if turn:
            table.copy_(table.roll(17,dims=-1))
            ctx[0]-=127
            positions[:q_width]-=127
        g.replay()
        torch.npu.synchronize()
        left(source)
        dense=left(consumer)
        entry={"same_indices":torch.equal(result_indices,dense),"changed_index_count":int((result_indices!=dense).sum().cpu())}
        checkpoints.append(entry)
    result["graph_replays"]=checkpoints
    print(json.dumps(result),flush=True)
    assert all(r["same_indices"] for r in checkpoints)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--npu",action="store_true")
    parser.add_argument("--capacity",type=int,choices=(131072,262144),default=131072)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
    run(bind(args.base,False),bind(args.candidate,True),"npu:0" if args.npu else "cpu",args.npu,args.capacity)
