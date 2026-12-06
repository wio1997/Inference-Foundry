"""Test the actual packed Prefill module with complete and incomplete rows mixed."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu

from probe_deepinfer_prefill_native_smla import case, load_module
from attention_prefill_packed import prefill_packed_if_supported


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C

    root = args.root
    load_module("deepinfer.ascend_910c.ops.mqa_metadata", root/"mqa_metadata.py")
    stock = load_module("task18_original_prefill", root/"attention_prefill.py").flash_mla_sparse_fwd
    rows, capacity = 512, 16384
    q,k,index3d,scale,sink,_ = case(rows,64,640,capacity,False,"npu:0",2613)
    idx = index3d.squeeze(1)
    for label, attn_sink in (("complete",sink), ("mixed",sink), ("mixed_no_sink",None)):
        selected = idx.clone()
        lengths = None
        if label != "complete":
            lengths = torch.full((rows,),640,dtype=torch.int32,device=q.device)
            lengths[::3] = 431
            lengths[::11] = 0
            selected[::7,3] = -1
            selected[::17,9] = capacity
        reference,_,ref_lse = stock(q,k,selected.unsqueeze(1),sm_scale=scale,attn_sink=attn_sink,topk_length=lengths)
        candidate = prefill_packed_if_supported(q,k,selected,scale,attn_sink,lengths,stock)
        assert candidate is not None
        output,lse = candidate
        valid = ((selected>=0)&(selected<capacity)).all(dim=-1)
        if lengths is not None:
            valid &= lengths>=selected.size(-1)
        fallback_equal = torch.equal(output[~valid],reference[~valid])
        has_finite = torch.isfinite(ref_lse)
        assert torch.equal(torch.isfinite(lse),has_finite)
        stable = prefill_packed_if_supported(q,k,selected,scale,attn_sink,lengths,stock)
        result = {"case":label, "rows":rows,"packed":int(valid.sum().cpu()),
                  "fallback_tensor_bitwise_equal":fallback_equal,
                  "bf16_max_abs":float((output.float()-reference.float()).abs().max().cpu()),
                  "lse_max_abs":float((lse[has_finite]-ref_lse[has_finite]).abs().max().cpu()),
                  "repeat_bitwise_equal":torch.equal(output,stable[0]) and torch.equal(lse,stable[1])}
        print(json.dumps(result),flush=True)
        assert fallback_equal and result["bf16_max_abs"] < .003 and result["lse_max_abs"] < .003
        assert result["repeat_bitwise_equal"]
    assert prefill_packed_if_supported(q[:128],k,idx[:128],scale,sink,None,stock) is None
    print(json.dumps({"small_prefill_fallback":True}),flush=True)


if __name__ == "__main__":
    main()
