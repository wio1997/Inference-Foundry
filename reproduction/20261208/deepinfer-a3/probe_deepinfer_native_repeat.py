"""Check repeated native MLA against stock on the precise earlier failure fixture."""

import json
from pathlib import Path
import sys

import torch
import torch_npu

from probe_deepinfer_prefill_native_smla import case, load_module, native_full_rows, oracle


def compare(actual, expected):
    error = (actual.float() - expected.float()).abs()
    row_max = error.flatten(1).amax(dim=1)
    rows = torch.nonzero(~torch.isfinite(row_max) | (row_max > 0.003), as_tuple=True)[0]
    return {"max_abs": float(row_max.max()), "rows_over_0_003": int(rows.numel()), "first_rows": rows[:12].tolist()}


def stock_result(prefill, q, k, ids, scale, sink):
    result, _, lse = prefill.flash_mla_sparse_fwd(q, k, ids, scale, attn_sink=sink)
    return result.cpu(), lse.cpu()


def main():
    root = Path(sys.argv[1])
    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C

    load_module("deepinfer.ascend_910c.ops.mqa_metadata", root/"mqa_metadata.py")
    prefill = load_module("task18_repeat_prefill", root/"attention_prefill.py")
    for rows, key_rows in ((512,16384),(2048,65536)):
        q,k,ids,scale,sink,_ = case(rows,64,640,key_rows,False,"npu:0",1266,sorted_unique=True)
        ids_cpu = ids.cpu()
        ids = ids_cpu.to(q.device)
        pick = [0,rows//2,rows-1]
        expected, expected_lse = oracle(q[pick],k,ids[pick],scale,sink,None)
        initial, initial_lse = native_full_rows(q,k,ids,scale,sink)
        initial, initial_lse = initial.cpu(),initial_lse.cpu()
        reference, reference_lse = stock_result(prefill,q,k,ids,scale,sink)
        initial_oracle = compare(initial[pick], expected)
        result = {
            "rows":rows, "key_rows":key_rows, "sorted_unique":True,
            "initial_native_vs_stock":compare(initial,reference),
            "initial_native_vs_oracle":initial_oracle,
            "stock_vs_oracle":compare(reference[pick],expected),
            "native_lse_vs_oracle":compare(initial_lse[pick],expected_lse),
            "stock_lse_vs_oracle":compare(reference_lse[pick],expected_lse),
            "repeats":[],
        }
        for attempt in range(9):
            if attempt % 3 == 0:
                label = "same_buffers"
                candidate = ids
            elif attempt % 3 == 1:
                label = "fresh_index_buffer"
                candidate = ids_cpu.to(q.device)
            else:
                label = "after_stock_prefill"
                candidate = ids_cpu.to(q.device)
                _ = stock_result(prefill,q,k,candidate,scale,sink)
            output,lse = native_full_rows(q,k,candidate,scale,sink)
            output,lse = output.cpu(),lse.cpu()
            result["repeats"].append(
                {"variant":label,"native_vs_stock":compare(output,reference),
                 "native_vs_initial":compare(output,initial),
                 "lse_vs_initial":compare(lse,initial_lse)}
            )
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
