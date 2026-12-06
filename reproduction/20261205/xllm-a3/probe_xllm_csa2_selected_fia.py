"""Compare existing dense and selected FP32 references with A3 FIAS on selected keys."""

import json
import statistics

import torch
import torch_npu


def prepare(indices, capacity):
    ids=indices.sort(dim=-1).values
    valid=(ids>=0)&(ids<capacity)
    valid[:,1:] &= ids[:,1:] != ids[:,:-1]
    return torch.where(valid,ids,0),valid


def softmax_value(q,key,valid,sink,scale):
    score=torch.bmm(q.float(),key.float().transpose(1,2))*scale
    score.masked_fill_(~valid[:,None,:],float("-inf"))
    row_max=score.amax(dim=-1).clamp_min(-1e30)
    exp=torch.exp(score-row_max.unsqueeze(-1))
    denom=exp.sum(dim=-1)+torch.exp(sink-row_max)
    return (torch.bmm(exp,key.float())/denom.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)).to(q.dtype)


def evaluate(q,key,idx,sink,method,tile):
    result=torch.empty_like(q)
    scale=q.size(-1)**-0.5
    dense_key = key.float() if method=="dense" else None
    for start in range(0,q.size(0),tile):
        end=min(start+tile,q.size(0))
        local=q[start:end]
        ids,valid=prepare(idx[start:end],key.size(0))
        if method=="dense":
            wide=torch.zeros((end-start,key.size(0)+1),dtype=torch.bool,device=q.device)
            wide.scatter_(1,torch.where(valid,ids,key.size(0)),valid)
            mask=wide[:,:-1]
            scores=torch.einsum("qhd,kd->qhk",local.float(),dense_key)
            scores.mul_(scale).masked_fill_(~mask.unsqueeze(1),float("-inf"))
            row_max=scores.amax(dim=-1).clamp_min(-1e30)
            scores.sub_(row_max.unsqueeze(-1)).exp_()
            denom=scores.sum(dim=-1)+torch.exp(sink-row_max)
            out=(torch.einsum("qhk,kd->qhd",scores,dense_key)
                 /denom.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)).to(local.dtype)
        else:
            selected=key.index_select(0,ids.reshape(-1)).view(ids.size(0),ids.size(1),key.size(-1))
            if method=="selected":
                out=softmax_value(local,selected,valid,sink,scale)
            else:
                no_valid=~valid.any(dim=1,keepdim=True)
                # Empty rows bypass the normalization with an explicit zero.
                kernel_valid=valid|no_valid
                key_tensor=selected.unsqueeze(1)
                vector,lse=torch_npu.npu_fused_infer_attention_score(
                    local.unsqueeze(2),key_tensor,key_tensor,
                    atten_mask=(~kernel_valid).contiguous(),num_heads=q.size(1),
                    num_key_value_heads=1,input_layout="BNSD",scale=scale,
                    pre_tokens=65535,next_tokens=65535,softmax_lse_flag=True,
                )
                factor=torch.sigmoid(lse.reshape(end-start,q.size(1))-sink)
                out=(vector.squeeze(2).float()*factor.unsqueeze(-1)).to(q.dtype)
                out=torch.where(no_valid.unsqueeze(-1),0,out)
        result[start:end].copy_(out)
    return result


def timed(fn):
    fn()
    torch.npu.synchronize()
    before=torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    samples=[]
    for _ in range(4):
        start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        result=fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return {"median_ms":statistics.median(samples),"peak_extra_bytes":torch.npu.max_memory_allocated()-before}


@torch.inference_mode()
def main():
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.npu.manual_seed(601435)
    device="npu:0"
    for rows,capacity in ((32,4096),(512,16384),(512,32768),(1024,65536)):
        q=torch.randn((rows,16,512),dtype=torch.bfloat16,device=device).mul_(.25)
        key=torch.randn((capacity,512),dtype=torch.bfloat16,device=device).mul_(.25)
        sink=torch.randn((16,),device=device)*.5
        idx=torch.randint(0,capacity,(rows,640),device=device,dtype=torch.int64)
        idx[::9,250:]=-1
        idx[-1].fill_(-1)
        ref = evaluate(q,key,idx,sink,"selected",64)
        trial=evaluate(q,key,idx,sink,"fia",64)
        maximum=float((ref.float()-trial.float()).abs().max().cpu())
        result={"rows":rows,"capacity":capacity,"maximum_error":maximum,"dummy_equal":torch.equal(ref[-1],trial[-1]),
                "finite":bool(torch.isfinite(trial).all().cpu())}
        print(json.dumps(result),flush=True)
        assert result["dummy_equal"] and result["finite"] and maximum<.003
        result["selected"]=timed(lambda: evaluate(q,key,idx,sink,"selected",64))
        result["fia"]=timed(lambda: evaluate(q,key,idx,sink,"fia",64))
        # Use an explicit dense matmul reference only at manageable per-tile capacities.
        if capacity <= 32768:
            result["dense"]=timed(lambda: evaluate(q,key,idx,sink,"dense",32))
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
