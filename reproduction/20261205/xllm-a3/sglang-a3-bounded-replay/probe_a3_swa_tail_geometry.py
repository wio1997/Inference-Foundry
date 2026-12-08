"""Compare the explicit A3 tail window against an FP32 reference."""

import argparse
import json

import torch

from a3_swa_tail_geometry import plan_tail


WINDOW = 128
HEADS = 32
DIM = 512


def fixture(device, *, aligned=False):
    extend, keep_whole = [256, 7, 19], [False, False, True]
    sequence = [384, 256, 146] if aligned else [383, 204, 291]
    plan = plan_tail(extend, sequence, keep_whole, tail_rows=WINDOW)
    positions = torch.cat([torch.arange(s - n, s, device=device) for n, s in zip(extend, sequence)])
    compact = plan.take_rows(positions)
    indices, lengths = plan.swa_inputs(compact, WINDOW)
    expected_floors = (256, 128, 0) if aligned else (255, 76, 0)
    expected_start = torch.cat([
        torch.arange(s - count, s).sub(127).clamp_min_(floor)
        for s, count, floor in zip(sequence, (128, 7, 19), expected_floors)
    ])
    assert plan.query_offsets == (0, 128, 135, 154)
    assert plan.replay_floors == expected_floors
    assert torch.equal(indices[:, 0, 0].cpu().long(), expected_start)
    expected_end = compact.cpu().long()
    assert torch.equal(lengths.cpu().flatten().long(), expected_end - expected_start + 1)
    for idx, start, end in zip(indices.cpu()[:, 0], expected_start.tolist(), expected_end.tolist()):
        assert idx.tolist() == list(range(start, end + 1)) + [-1] * (WINDOW - (end - start + 1))
    return plan, sequence, compact, indices, lengths


def paged(device, generator):
    cache = (torch.randn((9, WINDOW, 1, DIM), generator=generator) / 5).to(torch.bfloat16).to(device)
    table = torch.tensor([[1, 7, 3], [8, 0, 6], [2, 5, 4]], dtype=torch.int32, device=device)
    return cache, table


def logical_rows(cache, table, ids):
    safe = ids.clamp_min(0).to(torch.long)
    return cache[table[safe // WINDOW].long(), safe % WINDOW, 0]


def compare(device, ratio, bindings, plan, sequence, compact, indices, *, aligned):
    generator = torch.Generator().manual_seed(39821)
    rows = compact.numel()
    query = (torch.randn((rows, HEADS, DIM), generator=generator) / 3).to(torch.bfloat16).to(device)
    sinks = torch.linspace(-1.0, 1.0, HEADS, device=device)
    original, table = paged(device, generator)
    q_offsets = torch.tensor(plan.query_offsets, dtype=torch.int32, device=device)
    seq = torch.tensor(sequence, dtype=torch.int32, device=device)
    replay = plan.rebase_swa(sequence, table, window=WINDOW, page_size=WINDOW)
    assert aligned == (replay.page_indices is None)
    replayed_cache = replay.cache(original)
    opts = dict(cu_seqlens_q=q_offsets, seqused_ori_kv=replay.sequence_lengths, cmp_ratio=ratio, ori_mask_mode=4,
                ori_win_left=WINDOW - 1, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND")
    compressed = None
    compressed_inputs = {}
    metadata_inputs = {}
    if ratio:
        compressed, cmp_table = paged(device, generator)
        cmp_seq = torch.div(seq, ratio, rounding_mode="floor")
        residual = (seq % ratio) if ratio == 2 else None
        cmp_indices = torch.full((rows, 1, 512), -1, dtype=torch.int32, device=device)
        cmp_indices[:, 0, :16] = torch.arange(16, dtype=torch.int32, device=device)
        compressed_inputs.update(cmp_kv=compressed, cmp_block_table=cmp_table,
                                 cmp_sparse_indices=cmp_indices)
        metadata_inputs.update(cmp_topk=512, max_seqlen_cmp_kv=max(sequence) // ratio)
        opts.update(seqused_cmp_kv=cmp_seq, cmp_residual_kv=residual, cmp_mask_mode=3)
    else:
        opts["cmp_mask_mode"] = 0
        metadata_inputs["max_seqlen_cmp_kv"] = 0
    metadata = bindings.sparse_metadata(
        HEADS, 1, DIM, batch_size=len(sequence), max_seqlen_q=max(plan.query_lengths),
        max_seqlen_ori_kv=int(replay.sequence_lengths.max().item()), ori_topk=0,
        has_ori_kv=True, has_cmp_kv=bool(ratio), **metadata_inputs, **opts,
    )
    result, _ = bindings.sparse(
        query, ori_kv=replayed_cache, ori_block_table=replay.block_table,
        sinks=sinks, metadata=metadata, softmax_scale=DIM ** -0.5,
        **compressed_inputs, **opts,
    )
    # One FP32 attention/softmax over all actually visible keys and the sink.
    max_error = 0.0
    for request, (start, end) in enumerate(zip(plan.query_offsets, plan.query_offsets[1:])):
        selected = indices[start:end, 0]
        keys = logical_rows(original, table[request], selected)
        valid = selected >= 0
        if compressed is not None:
            cmp_positions = cmp_indices[start:end, 0, :16]
            keys = torch.cat((keys, logical_rows(compressed, cmp_table[request], cmp_positions)), dim=1)
            valid = torch.cat((valid, cmp_positions >= 0), dim=1)
        logits = torch.einsum("rhd,rkd->rhk", query[start:end].float(), keys.float()) * DIM ** -0.5
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        normalizer = torch.logaddexp(logits.logsumexp(-1), sinks)
        oracle = torch.einsum("rhk,rkd->rhd", (logits - normalizer[:, :, None]).exp(), keys.float())
        error = (result[start:end].float() - oracle).abs().max().item()
        max_error = max(max_error, error)
    if not torch.isfinite(result).all().item() or max_error > 0.003:
        raise ValueError(f"A3 ratio {ratio} rebased tail differs from the FP32 reference: {max_error}")
    return {"cmp_ratio": ratio, "rows": rows, "head_dimension": DIM, "query_heads": HEADS,
            "query_offsets": plan.query_offsets, "replay_floors": plan.replay_floors,
            "paged_mapping_noncontiguous": True, "mixed_whole_and_compact_requests": True,
            "reuses_original_kv_pages": aligned, "max_abs_fp32_difference": max_error}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratio", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.ratio is None:
        for aligned in (False, True):
            plan, sequence, _, _, _ = fixture("cpu", aligned=aligned)
            cache, table = paged("cpu", torch.Generator().manual_seed(81))
            result = plan.rebase_swa(sequence, table, window=WINDOW, page_size=WINDOW)
            assert aligned == (result.cache(cache) is cache)
            for request, (before, after) in enumerate(zip(sequence, result.sequence_lengths.tolist())):
                expected = logical_rows(cache, table[request], torch.arange(before-after, before))
                actual = logical_rows(result.cache(cache), result.block_table[request], torch.arange(after))
                assert torch.equal(actual, expected)
            print(json.dumps({"arch": "cpu", "query_offsets": plan.query_offsets, "replay_floors": plan.replay_floors,
                              "reuses_original_kv_pages": aligned}))
        return
    import torch_npu  # noqa: F401
    from a3_donor_bindings_g4 import make_bindings

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected a single leased logical device")
    torch.npu.set_device(0)
    device = "npu:0"
    bindings = make_bindings()
    for aligned in (False, True):
        plan, sequence, compact, indices, _ = fixture(device, aligned=aligned)
        result = compare(device, args.ratio, bindings, plan, sequence, compact, indices, aligned=aligned)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
