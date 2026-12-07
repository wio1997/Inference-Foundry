"""Verify one native MLA request per query against the measured packed path."""

import argparse
import json
from pathlib import Path

import torch

from attention_prefill_packed import packed_one_query_attention
from probe_deepinfer_prefill_native_smla import case, load_module, oracle


class ReferenceProvider:
    def npu_sparse_flash_mla_metadata(self, heads, key_heads, dim, **options):
        assert key_heads == 1 and options["max_seqlen_q"] == 1
        assert options["ori_mask_mode"] == 4 and options["ori_win_left"] == 127
        assert options["cmp_mask_mode"] == 3 and options["cmp_ratio"] == 1
        return options

    def npu_sparse_flash_mla(
        self, query, *, ori_kv, ori_block_table, seqused_ori_kv, cmp_kv, cmp_block_table,
        cmp_sparse_indices, cmp_topk_length, softmax_scale, metadata, **options,
    ):
        assert query.size(0) == metadata["batch_size"] == ori_block_table.size(0)
        outputs = []
        normalizers = []
        assert cmp_kv is ori_kv and cmp_block_table is ori_block_table
        for row, (query_row, table, length) in enumerate(zip(query, ori_block_table, seqused_ori_kv, strict=True)):
            all_keys = ori_kv[table.long()].reshape(-1, query.size(-1)).float()
            end = int(length)
            first = max(0, end - 128)
            prefix = cmp_sparse_indices[row, 0, :int(cmp_topk_length[row])].long()
            assert torch.equal(prefix, torch.arange(first))
            keys = torch.cat((all_keys[prefix], all_keys[first:end]))
            logits = query_row.float() @ keys.T * softmax_scale
            outputs.append((torch.softmax(logits, dim=-1) @ keys).to(query.dtype))
            normalizers.append(torch.logsumexp(logits, dim=-1))
        return torch.stack(outputs), torch.stack(normalizers)


def inputs(rows, heads, key_count, device, irregular):
    query, key, indices3d, scale, sink, _ = case(rows, heads, 640, key_count, False, device, 8120)
    indices = indices3d.squeeze(1)
    lengths = None
    if irregular:
        lengths = torch.full((rows,), 640, dtype=torch.int32, device=device)
        lengths[::3] = 431
        lengths[::11] = 0
        indices[::7, 3] = -1
        indices[::17, 127] = key_count
        indices[::19, 128] = -2
        indices[:, 257] = indices[:, 256]
    return query, key, indices, scale, sink, lengths


def compare(reference, changed):
    ref, ref_lse = reference
    out, lse = changed
    valid = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), valid)
    assert torch.equal(lse[~valid], ref_lse[~valid])
    assert torch.equal(out[~valid.any(dim=1)], ref[~valid.any(dim=1)])
    max_value = float((out.float() - ref.float()).abs().max().cpu())
    max_lse = float((lse[valid] - ref_lse[valid]).abs().max().cpu())
    assert max_value < 0.003 and max_lse < 0.003, (max_value, max_lse)
    return {"output_max_abs": max_value, "lse_max_abs": max_lse}


def cpu_cases():
    provider = ReferenceProvider()
    for dtype in (torch.int32, torch.int64):
        for use_sink in (False, True):
            query, key, indices, scale, sink, lengths = inputs(67, 4, 1337, "cpu", True)
            real_sink = sink if use_sink else None
            expected = oracle(query, key, indices.unsqueeze(1), scale,
                              sink if use_sink else torch.full_like(sink, -1e30), lengths)
            got = packed_one_query_attention(query, key, indices.to(dtype), scale, real_sink, lengths, ops=provider)
            corrected_expectation = (expected[0].to(query.dtype), expected[1])
            print(json.dumps({"mode": "cpu", "indices": str(dtype), "sink": use_sink,
                              "rows": 67, **compare(corrected_expectation, got)}))


def device_cases(source, control):
    import torch_npu  # noqa: F401

    visible = torch.npu.device_count()
    if visible != 1:
        raise RuntimeError(f"Expected one leased logical NPU, got {visible}")
    torch.npu.set_device(0)
    print("Selected the leased NPU", flush=True)
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from probe_deepinfer_packed_dense_prefill import event_time

    print("Loaded the pinned native provider", flush=True)
    load_module("deepinfer.ascend_910c.ops.mqa_metadata", source / "mqa_metadata.py")
    original = load_module("task18_packed_control", control).packed_dense_attention
    stock = load_module("task18_stock_attention", source / "attention_prefill.py").flash_mla_sparse_fwd

    for rows, irregular, use_sink in ((512, True, True), (517, True, False), (2048, False, True), (2048, True, True)):
        print(f"Checking {rows} query rows, mixed={irregular}, sink={use_sink}", flush=True)
        tensors = inputs(rows, 64, 16384 if rows < 1024 else 65536, "npu:0", irregular)
        query, key, indices, scale, sink, lengths = tensors
        if not use_sink:
            sink = None
        args = query, key, indices, scale, sink, lengths
        baseline = lambda: original(*args)
        candidate = lambda: packed_one_query_attention(*args)
        reference, _, reference_lse = stock(query, key, indices.unsqueeze(1), sm_scale=scale,
                                             attn_sink=sink, topk_length=lengths)
        expected = baseline()
        previous = torch.npu.get_sync_debug_mode()
        torch.npu.set_sync_debug_mode(2)
        try:
            got = candidate()
            repeated = candidate()
        finally:
            torch.npu.set_sync_debug_mode(previous)
        torch.npu.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(got, repeated))
        print(json.dumps({
            "mode": "npu", "rows": rows, "mixed": irregular, "sink": use_sink,
            "versus_current_packed": compare(expected, got),
            "versus_stock": compare((reference, reference_lse), got),
            "strict_sync_guard": True, "bitwise_repeat": True,
            "current_packed": event_time(baseline), "one_query": event_time(candidate),
        }), flush=True)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--control", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.source is None:
        cpu_cases()
    else:
        device_cases(args.source, args.control)


if __name__ == "__main__":
    main()
