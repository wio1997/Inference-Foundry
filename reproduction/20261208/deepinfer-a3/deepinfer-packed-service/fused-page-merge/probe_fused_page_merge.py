"""Check the exact packed-prefill output merge, then time both native paths."""

import argparse
import json
from pathlib import Path

import torch

from probe_deepinfer_prefill_native_smla import case, load_module


def cpu_check():
    rng = torch.Generator().manual_seed(8901)
    rows, pages, heads, dim = 7, 5, 4, 32
    values = torch.randn(rows, pages, heads, dim, generator=rng).bfloat16()
    probability = torch.rand(rows, pages, heads, generator=rng)
    has_keys = torch.rand(rows, pages, generator=rng) > 0.35
    has_keys[0].zero_()
    values[~has_keys] = float("nan")
    expected = (values.float().masked_fill(~has_keys[..., None, None], 0)
                * probability.unsqueeze(-1)).sum(dim=1).bfloat16()

    offsets = torch.arange(rows * heads * dim)
    slot, column = offsets.div(heads * dim, rounding_mode="floor"), offsets % (heads * dim)
    head = offsets.div(dim, rounding_mode="floor") % heads
    accum = torch.zeros_like(offsets, dtype=torch.float32)
    for page in range(pages):
        mask = has_keys[slot, page]
        valid_slots = slot[mask]
        values_flat = values[:, page].reshape(rows, -1)
        accum[mask] += values_flat[valid_slots, column[mask]].float() * probability[valid_slots, page, head[mask]]
    torch.testing.assert_close(accum.view_as(expected).bfloat16(), expected, atol=0.002, rtol=0.01)
    assert torch.count_nonzero(accum[:heads * dim]) == 0
    print(json.dumps({"scope": "CPU index and mask semantics only", "rows": rows, "pages": pages,
                      "masked_nan_pages": True, "empty_row_exact": True}))


def npu_cases(args):
    import torch_npu  # noqa: F401

    visible = torch.npu.device_count()
    if visible != 1:
        raise ValueError(f"Expected one leased logical NPU, got {visible}")
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from probe_deepinfer_packed_dense_prefill import event_time

    baseline = load_module("task18_merge_control", args.baseline)
    candidate = load_module("task18_merge_candidate", args.candidate)
    assert candidate._FUSED_PAGE_MERGE
    kernel = candidate._merge_packed_pages
    launches = 0

    class RecordingKernel:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def record(*tensors):
                nonlocal launches
                launches += 1
                return launch(*tensors)

            return record

    candidate._merge_packed_pages = RecordingKernel()
    for rows, irregular, use_sink in ((512, True, True), (517, True, False), (2048, False, True),
                                      (2048, True, True)):
        size = 16384 if rows < 1024 else 65536
        query, key, indices, scale, sink, _ = case(rows, 64, 640, size, False, "npu:0", 11319)
        indices = indices.squeeze(1)
        lengths = None
        if irregular:
            lengths = torch.full((rows,), 640, dtype=torch.int32, device=query.device)
            lengths[::3] = 431
            lengths[::11] = 0
            indices[::7, 3] = -1
            indices[::17, 127] = size
            indices[::19, 128] = -2
        case_args = query, key, indices, scale, sink if use_sink else None, lengths
        eager = lambda: baseline.packed_dense_attention(*case_args)
        fused = lambda: candidate.packed_dense_attention(*case_args)
        expected, expected_lse = eager()
        previous = torch.npu.get_sync_debug_mode()
        torch.npu.set_sync_debug_mode(2)
        before = launches
        try:
            output, lse = fused()
        finally:
            torch.npu.set_sync_debug_mode(previous)
        torch.npu.synchronize()
        assert launches - before == (rows + baseline._CHUNK_ROWS - 1) // baseline._CHUNK_ROWS
        torch.testing.assert_close(expected, output, atol=0.002, rtol=0.015)
        assert torch.equal(expected_lse, lse)
        if lengths is not None:
            empty = lengths == 0
            assert torch.count_nonzero(output[empty]) == 0
        print(json.dumps({"scope": "NPU packed Prefill, identical page provider and inputs",
                          "rows": rows, "irregular": irregular, "sink": use_sink,
                          "output_max_abs": float((expected.float() - output.float()).abs().max().cpu()),
                          "lse_bitwise_equal": True, "strict_sync_guard": True,
                          "baseline": event_time(eager), "fused_merge": event_time(fused)}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--candidate", type=Path)
    opt = cli.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if opt.baseline is None and opt.candidate is None:
            cpu_check()
        elif opt.baseline is not None and opt.candidate is not None:
            npu_cases(opt)
        else:
            cli.error("--baseline and --candidate must be supplied together")
