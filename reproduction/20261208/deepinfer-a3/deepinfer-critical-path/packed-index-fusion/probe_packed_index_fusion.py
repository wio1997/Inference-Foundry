"""Check exact Pack/MLA results and steady-state timings on one Ascend device."""

import json
import os
from pathlib import Path

import torch
import torch_npu

from probe_deepinfer_packed_dense_prefill import event_time
from probe_deepinfer_prefill_native_smla import case, load_module


def assert_equal(expected, actual):
    if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
        raise ValueError("Packed Prefill output or LSE changed")


@torch.inference_mode()
def main():
    import vllm_ascend.vllm_ascend_C

    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        raise ValueError("Expected exactly one logical Ascend device")
    torch.npu.set_device(0)
    stock = load_module("index_fusion_stock", Path("original.py"))
    os.environ["DEEPINFER_TASK18_PACKED_INDEX_FUSED"] = "1"
    fused = load_module("index_fusion_candidate", Path("candidate.py"))
    if not fused._native_eager_allowed():
        raise ValueError("Eager NPU path is unavailable")
    results = []
    for rows, with_lengths, dtype in ((512, True, torch.int32), (515, False, torch.int64), (2048, True, torch.int32)):
        query, key, indices, scale, sink, _ = case(rows, 64, 640, 16384, False, "npu:0", 2713 + rows)
        padded = torch.empty((rows, 647), dtype=dtype, device=query.device)
        indices_view = padded[:, :640]
        indices_view.copy_(indices.squeeze(1))
        indices = indices_view
        indices[::19, 1] = -1
        indices[::21, 32] = key.size(0)
        indices[::23, 331] = indices[::23, 330]
        indices[::31, 128:256] = -1
        lengths = None
        if with_lengths:
            lengths = torch.full((rows,), 640, dtype=torch.int32, device=query.device)
            lengths[::3] = 431
            lengths[::11] = 0
        inputs = (query, key, indices, scale, sink, lengths)
        expected = stock.prefill_packed_if_supported(*inputs)
        assert_equal(expected, fused.prefill_packed_if_supported(*inputs))
        previous = torch.npu.get_sync_debug_mode()
        torch.npu.set_sync_debug_mode(2)
        try:
            actual = fused.prefill_packed_if_supported(*inputs)
        finally:
            torch.npu.set_sync_debug_mode(previous)
        torch.npu.synchronize()
        assert_equal(expected, actual)
        results.append({
            "rows": rows,
            "with_lengths": with_lengths,
            "index_dtype": str(dtype),
            "bitwise_equal_output_and_lse": True,
            "strict_sync_guard": "passed",
            "stock_timing": event_time(lambda: stock.prefill_packed_if_supported(*inputs)),
            "fused_timing": event_time(lambda: fused.prefill_packed_if_supported(*inputs)),
        })
    print(json.dumps({"scope": "One logical Ascend 910C device with real native Packed MLA.", "cases": results}, indent=2))


if __name__ == "__main__":
    main()
