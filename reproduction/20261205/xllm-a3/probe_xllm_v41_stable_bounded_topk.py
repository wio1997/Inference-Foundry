"""Measure a bounded exact replacement for stable full-score sorting."""

import argparse
import json
import statistics

import torch


def baseline(scores, k):
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k].sort(dim=-1).values


def bounded(scores, k):
    # Preserve the current sorting behavior for exceptional numeric inputs.
    if bool((torch.isnan(scores) | torch.isposinf(scores)).any().item()):
        return baseline(scores, k)
    width = scores.size(-1)
    all_masked = scores.amax(dim=-1, keepdim=True) == float("-inf")
    # Ascend TopK needs a finite placeholder for the all-masked long row.
    prepared = scores.masked_fill(all_masked, 0.0)
    values, indices = prepared.topk(k, dim=-1, sorted=True)
    cutoff = values[..., -1:]
    strict = values > cutoff
    strict_indices = torch.where(strict, indices, width)
    ranks = torch.arange(width, dtype=torch.int32, device=scores.device)
    ties = torch.where(prepared == cutoff, ranks, width)
    earliest_ties = ties.topk(k, dim=-1, largest=False, sorted=True).values.long()
    missing = k - strict.sum(dim=-1, keepdim=True)
    chosen_ties = torch.where(torch.arange(k, device=scores.device) < missing, earliest_ties, width)
    return torch.cat((strict_indices, chosen_ties), dim=-1).sort(dim=-1).values[..., :k]


def selective(scores, k):
    if k == scores.size(-1):
        return baseline(scores,k)
    row_maximum = scores.amax(dim=-1, keepdim=True)
    all_masked = row_maximum == float("-inf")
    exceptional = torch.isnan(row_maximum) | torch.isposinf(row_maximum)
    prepared = scores.masked_fill(all_masked | exceptional, 0.0)
    values, indices = prepared.topk(k + 1, dim=-1, sorted=True)
    tied = values[..., k-1:k] == values[..., k:k+1]
    fallback = ((tied & ~all_masked) | exceptional).reshape(-1).nonzero().reshape(-1)
    chosen = indices[..., :k].sort(dim=-1).values
    natural = torch.arange(k, device=scores.device)
    chosen = torch.where(all_masked, natural, chosen)
    if fallback.numel():
        selected = baseline(scores.index_select(0, fallback), k)
        chosen.index_copy_(0, fallback, selected)
    return chosen


def time_device(operation, *args):
    operation(*args)
    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        start,finish=(torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        result=operation(*args)
        finish.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(finish))
        del result
    return {"median_ms":statistics.median(times),"extra_peak_bytes":torch.npu.max_memory_allocated()-before}


def check(rows, width, npu, heavy, method):
    rng=torch.Generator().manual_seed(211288+width)
    scores=torch.randn((rows,width),generator=rng,dtype=torch.float32)
    if heavy:
        scores[::3]=scores[::3].clamp_min_(0).mul_(16).round_().div_(16)
    cutoff=torch.linspace(width*.17,width*.95,rows).long()
    scores.masked_fill_(torch.arange(width)[None,:]>=cutoff[:,None],float("-inf"))
    scores[-1].fill_(float("-inf"))
    if heavy:
        scores[-2].fill_(0.)
        if method == "selective":
            scores[-3,509:].fill_(float("-inf"))
    if npu:
        scores=scores.npu()
    k=512
    expected=baseline(scores,k)
    operation = bounded if method == "bounded" else selective
    actual=operation(scores,k)
    result={"rows":rows,"capacity":width,"k":k,"exact":torch.equal(expected,actual),
            "diff":int((expected!=actual).sum().cpu()),"heavy_ties":heavy,"method":method}
    print(json.dumps(result),flush=True)
    assert result["exact"]
    if npu:
        result["stable_full_sort"]=time_device(baseline,scores,k)
        result["variant"]=time_device(operation,scores,k)
        print(json.dumps(result),flush=True)
    else:
        scores[0,11]=float("nan")
        scores[0,27]=float("inf")
        assert torch.equal(baseline(scores,k),operation(scores,k))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu",action="store_true")
    parser.add_argument("--method",choices=("bounded","selective"),default="selective")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
    for shape in ((64,16384),(32,32768),(16,262144)):
        if args.method=="selective":
            check(*shape,args.npu,False,args.method)
        check(*shape,args.npu,True,args.method)
