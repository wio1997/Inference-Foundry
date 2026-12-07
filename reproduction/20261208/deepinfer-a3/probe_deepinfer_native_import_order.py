"""Measure whether loading the stock attention module changes native MLA errors."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch_npu

from probe_deepinfer_prefill_native_smla import case, load_module, native_full_rows, oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--load-stock", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C

    if args.load_stock:
        load_module("deepinfer.ascend_910c.ops.mqa_metadata", args.root/"mqa_metadata.py")
        load_module("task18_native_import_control", args.root/"attention_prefill.py")
    rows, key_rows = 512, 16384
    q,k,ids,scale,sink,_ = case(rows,64,640,key_rows,False,"npu:0",1266,sorted_unique=True)
    ids = ids.cpu().to(q.device)
    sample = sorted({0,1,2,3,rows-1,*range(0,rows,32)})
    expected,_ = oracle(q[sample],k,ids[sample],scale,sink,None)
    first = None
    data = []
    for i in range(9):
        outputs,_ = native_full_rows(q,k,ids,scale,sink)
        actual = outputs.cpu().float()
        if first is None:
            first = actual.clone()
        numerical_error = (actual[sample]-expected).abs().flatten(1).amax(1)
        replay_error = (first-actual).abs().flatten(1).amax(1)
        data.append({"max_sample_oracle_error":float(numerical_error.max()),
                     "sample_rows_over_0_003":int((numerical_error>0.003).sum()),
                     "max_replay_error":float(replay_error.max()),
                     "rows_changed":int((replay_error!=0).sum())})
    print(json.dumps({"load_stock":args.load_stock,"triton_imported": "triton" in sys.modules,
                      "rows":rows,"key_rows":key_rows,"sample_rows":len(sample),"runs":data}),flush=True)


if __name__ == "__main__":
    main()
