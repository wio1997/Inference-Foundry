"""Verify row-local mHC residual reuse against the actual xLLM native kernel."""

import json
from pathlib import Path
import statistics
import sys

import torch
import torch_npu

from probe_xllm_v41_hc_post_reuse import load_methods


def timed(method, x, residual, post, comb):
    samples = []
    for _ in range(4):
        working = residual.clone()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        start,end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = method(x, working, post, comb)
        end.record()
        torch.npu.synchronize()
        samples.append((start.elapsed_time(end),torch.npu.max_memory_allocated() - before))
        del result,working
    return {"median_ms": statistics.median(t for t,_ in samples),
            "peak_extra_bytes":max(b for _,b in samples)}


@torch.inference_mode()
def main():
    from xllm import xllm_export
    from xllm.python import initialize_runtime

    initialize_runtime()
    from xllm.python.kernels_npu.hyper_connection import hc_post
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(391104)
    device="npu:0"
    model=load_methods(Path(sys.argv[1]),hc_post)
    for rows in (513,3073,16385):
        width, streams = 5120,4
        x=torch.randn(rows,width,device=device,dtype=torch.bfloat16).mul_(.25)
        residual=torch.randn(rows,streams,width,device=device,dtype=torch.bfloat16).mul_(.25)
        post=torch.rand(rows,streams,device=device,dtype=torch.float32)
        comb=torch.rand(rows,streams,streams,device=device,dtype=torch.float32)
        expected=model.hc_post(x,residual,post,comb)
        working=residual.clone()
        actual=model.hc_post_reuse_owned(x,working,post,comb)
        exact=torch.equal(expected,actual)
        owns=actual.data_ptr()==working.data_ptr()
        result={"rows":rows,"width":width,"streams":streams,"exact":exact,"reuses":owns}
        print(json.dumps(result),flush=True)
        assert exact and owns
        del expected,actual,working
        if rows==16385:
            result["baseline"]=timed(model.hc_post,x,residual,post,comb)
            result["inplace"]=timed(model.hc_post_reuse_owned,x,residual,post,comb)
            print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
