#!/usr/bin/env python3
"""Check the packed Prefill device mask with the production sync guard."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu

from attention_prefill_packed import prefill_packed_if_supported
from probe_deepinfer_packed_dense_prefill import event_time
from probe_deepinfer_prefill_native_smla import case, load_module


def check(stock, label, rows, use_sink):
    capacity = 16384 if rows <= 512 else 65536
    query, key, indices3d, scale, sink, _ = case(rows, 64, 640, capacity, False, "npu:0", 2613)
    indices = indices3d.squeeze(1)
    lengths = None
    if label == "mixed":
        lengths = torch.full((rows,), 640, dtype=torch.int32, device=query.device)
        lengths[::3] = 431
        lengths[::11] = 0
        indices[::7, 3] = -1
        indices[::17, 9] = capacity
    sink = sink if use_sink else None

    def reference():
        output, _, lse = stock(query, key, indices.unsqueeze(1), sm_scale=scale,
                               attn_sink=sink, topk_length=lengths)
        return output, lse

    def candidate():
        packed = prefill_packed_if_supported(query, key, indices, scale, sink, lengths)
        assert packed is not None
        return packed

    ref, ref_lse = reference()
    previous = torch.npu.get_sync_debug_mode()
    torch.npu.set_sync_debug_mode(2)
    try:
        out, lse = candidate()
        repeated, repeated_lse = candidate()
    finally:
        torch.npu.set_sync_debug_mode(previous)
    torch.npu.synchronize()
    finite = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.equal(lse[~finite], ref_lse[~finite])
    assert torch.equal(out, repeated) and torch.equal(lse, repeated_lse)
    max_error = float((out.float() - ref.float()).abs().max().cpu())
    lse_error = float((lse[finite] - ref_lse[finite]).abs().max().cpu())
    assert max_error < 0.003 and lse_error < 0.003
    result = {"case": label, "rows": rows, "sink": use_sink, "strict_sync_guard": "passed",
              "bf16_max_abs": max_error, "lse_max_abs": lse_error,
              "empty_lse_sign_preserved": True, "repeat_bitwise_equal": True}
    print(json.dumps(result), flush=True)
    result["stock"] = event_time(reference)
    result["packed"] = event_time(candidate)
    print(json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C

    source = args.source
    load_module("deepinfer.ascend_910c.ops.mqa_metadata", source / "mqa_metadata.py")
    stock = load_module("task18_stock_prefill", source / "attention_prefill.py").flash_mla_sparse_fwd
    for label, rows, use_sink in (("complete", 2048, True), ("mixed", 512, True), ("mixed", 512, False)):
        check(stock, label, rows, use_sink)


if __name__ == "__main__":
    main()
