"""Try the dense paged MLA kernel with explicitly gathered, per-query KV pages."""

import argparse
import json
from pathlib import Path
import statistics

import torch
import torch_npu

from probe_deepinfer_prefill_native_smla import case, load_module, oracle


def dense_selected(q, k, idx, scale, sink, chunk):
    native = torch.ops._C_ascend
    rows, heads, dimension = q.shape
    width = idx.size(-1)
    assert width % 128 == 0
    page_width = width // 128
    result = torch.empty_like(q)
    lse = torch.empty((rows,heads),dtype=torch.float32,device=q.device)
    # The provider requires a sink tensor. This value underflows its weight
    # to zero for finite attention data; the real sink is applied once below.
    zero_weight_sink = torch.full_like(sink, -1e30)
    opts = dict(cmp_ratio=0,ori_mask_mode=4,cmp_mask_mode=0,ori_win_left=127,ori_win_right=0,
                layout_q="TND",layout_kv="PA_BBND",topk_value_mode=1)
    for start in range(0,rows,chunk):
        end=min(start+chunk,rows)
        local=end-start
        # Key indices remain in their original order and repeated slots contribute once
        # per occurrence, as in the stock Triton attention.
        picked=k.index_select(0,idx[start:end].reshape(-1).long()).view(-1,128,1,dimension)
        queries = local*page_width
        query = q[start:end].repeat_interleave(page_width, dim=0)
        table=torch.arange(queries,dtype=torch.int32,device=q.device).view(-1,1)
        cu_q=torch.arange(queries+1,dtype=torch.int32,device=q.device)
        used=torch.full((queries,),128,dtype=torch.int32,device=q.device)
        metadata=native.npu_sparse_flash_mla_metadata(
            heads,1,dimension,cu_seqlens_q=cu_q,seqused_ori_kv=used,batch_size=queries,
            max_seqlen_q=1,max_seqlen_ori_kv=128,has_ori_kv=True,has_cmp_kv=False,**opts,
        )
        output, normalization=native.npu_sparse_flash_mla(
            query,ori_kv=picked,ori_block_table=table,cu_seqlens_q=cu_q,seqused_ori_kv=used,
            sinks=zero_weight_sink,metadata=metadata,softmax_scale=scale,return_softmax_lse=True,**opts,
        )
        normalization=normalization.reshape(local,page_width,heads).float()
        output=output.reshape(local,page_width,heads,dimension).float()
        one_lse=torch.logsumexp(normalization,dim=1)
        full_lse=torch.logaddexp(one_lse,sink)
        weights=torch.exp(normalization-full_lse[:,None,:])
        result[start:end].copy_((output*weights.unsqueeze(-1)).sum(dim=1))
        lse[start:end].copy_(one_lse)
    return result,lse


def event_time(fn):
    fn()
    torch.npu.synchronize()
    base=torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    samples=[]
    for _ in range(4):
        begin,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
        begin.record()
        value=fn()
        end.record()
        torch.npu.synchronize()
        samples.append(begin.elapsed_time(end))
        del value
    return {"median_ms":statistics.median(samples),"peak_extra_bytes":torch.npu.max_memory_allocated()-base}


def check(root):
    load_module("deepinfer.ascend_910c.ops.mqa_metadata",root/"mqa_metadata.py")
    prefill=load_module("task18_packed_dense_prefill_control",root/"attention_prefill.py")
    for rows, key_rows in ((17,1024),(512,16384),(2048,65536)):
        data=case(rows,64,640,key_rows,False,"npu:0",1266,sorted_unique=False)
        q,k,idx,scale,sink,_=data
        picks=sorted({0,rows//2,rows-1})
        cpu_expected,cpu_lse=oracle(q[picks],k,idx[picks],scale,sink,None)
        def stock():
            a,_,b=prefill.flash_mla_sparse_fwd(q,k,idx,scale,attn_sink=sink)
            return a,b
        original,original_lse=stock()
        for chunk in (32,64,128):
            candidate,candidate_lse=dense_selected(q,k,idx,scale,sink,chunk)
            result={"rows":rows,"key_rows":key_rows,"chunk":chunk,
                    "native_vs_stock":float((candidate.float()-original.float()).abs().max().cpu()),
                    "native_vs_oracle":float((candidate[picks].cpu().float()-cpu_expected).abs().max()),
                    "lse_vs_oracle":float((candidate_lse[picks].cpu()-cpu_lse).abs().max()),
                    "stock_vs_oracle":float((original[picks].cpu().float()-cpu_expected).abs().max())}
            print(json.dumps(result),flush=True)
            assert result["native_vs_stock"] < 0.003
            for _ in range(2):
                again,_=dense_selected(q,k,idx,scale,sink,chunk)
                assert torch.equal(candidate,again)
            result["native"]=event_time(lambda: dense_selected(q,k,idx,scale,sink,chunk))
            result["stock"]=event_time(stock)
            result["repeat_bitwise_equal"]=True
            print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C
    check(args.root)
