"""Check paged Sparse MLA against a causal FP32 oracle on nonconstant inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


BLOCK = 128
WINDOW = 128
DIM = 512
HEADS = 16
TOPK = 512


def pages(sequences):
    page_counts = [(seq.size(0) + BLOCK - 1) // BLOCK for seq in sequences]
    width = max(page_counts)
    table = torch.zeros((len(sequences), width), dtype=torch.int32)
    pool = torch.zeros((1 + sum(page_counts), BLOCK, 1, DIM), dtype=torch.bfloat16)
    start = 1
    for rank, (seq, count) in enumerate(zip(sequences, page_counts, strict=True)):
        pool[start:start+count].view(-1, DIM)[:seq.size(0)].copy_(seq)
        table[rank, :count] = torch.arange(start, start+count, dtype=torch.int32)
        start += count
    return pool, table


def select_rows(committed, width, rng):
    # Include the newest compressed keys so the oracle exercises the right-down mask.
    count = min(committed, TOPK - 1)
    selection = torch.full((width, 1, TOPK), -1, dtype=torch.int32)
    for row in range(width):
        prefix = torch.randperm(committed - 1, generator=rng)[:count - 1]
        keys = torch.cat((prefix, torch.tensor([committed - 1]))).sort().values
        selection[row, 0, :count] = keys.to(torch.int32)
    return selection


def mark_visible_rows(swa, compressed, signature):
    """Use one-hots to expose a lost row with uniform attention scores."""
    for row in (*swa, *compressed):
        row.zero_()
    for keys in swa if signature == "swa" else compressed:
        indices = torch.arange(keys.size(0))
        if signature == "swa":
            channels = indices
        else:
            # Keep the 128 keys near the causal edge in distinct channels.
            edge = max(0, keys.size(0) - 128)
            channels = torch.where(indices >= edge, indices - edge, 128 + indices % (DIM - 128))
        keys[indices, channels] = 0.625


def case(ratio, widths, ops, device, diagnose=False, signature=None, check_zero_residue=False):
    rng = torch.Generator().manual_seed(51031 + ratio)
    context = [1537, 2059]
    compact_swa_lengths = [min(WINDOW - 1, end - width) + width for end, width in zip(context, widths, strict=True)]
    committed = [n // ratio for n in context]
    residual = [n % ratio for n in context]
    query = torch.randn((sum(widths), HEADS, DIM), generator=rng).mul_(0.31).bfloat16()
    swa = [torch.randn((n, DIM), generator=rng).mul_(0.28).bfloat16() for n in compact_swa_lengths]
    compressed = [torch.randn((n, DIM), generator=rng).mul_(0.35).bfloat16() for n in committed]
    selections = [select_rows(n, width, rng) for n, width in zip(committed, widths, strict=True)]
    sinks = torch.linspace(-2.0, 0.5, HEADS, dtype=torch.float32)
    if signature is not None:
        query.zero_()
        sinks.zero_()
        mark_visible_rows(swa, compressed, signature)
    scale = DIM ** -0.5
    expected = []
    offset = 0
    for seq, width in enumerate(widths):
        for row in range(width):
            visible_swa = compact_swa_lengths[seq] - width + row + 1
            recent = swa[seq][max(0, visible_swa - WINDOW):visible_swa]
            absolute_query_end = context[seq] - width + row + 1
            visible_compressed = absolute_query_end // ratio
            picked = selections[seq][row, 0].long()
            picked = picked[(picked >= 0) & (picked < visible_compressed)]
            keys = torch.cat((recent, compressed[seq][picked]), dim=0).float()
            if signature is not None:
                expected.append((keys.sum(dim=0) / (keys.size(0) + 1)).expand(HEADS, DIM))
            else:
                scores = query[offset + row].float() @ keys.T * scale
                weight = torch.softmax(torch.cat((scores, sinks[:, None]), dim=-1), dim=-1)[:, :-1]
                expected.append(weight @ keys)
        offset += width
    oracle = torch.stack(expected)

    host_swa, host_swa_table = pages(swa)
    host_cmp, host_cmp_table = pages(compressed)
    if ops is None:
        for source, data, table in ((swa, host_swa, host_swa_table), (compressed, host_cmp, host_cmp_table)):
            for row, seq in enumerate(source):
                assert torch.equal(data[table[row].long()].reshape(-1, DIM)[:seq.size(0)], seq)
        assert bool(torch.isfinite(oracle).all()) and float(oracle.var()) > 0
        return {"ratio": ratio, "query_widths": widths, "signature": signature, "cache_round_trip_exact": True,
                "oracle_abs_max": float(oracle.abs().max())}
    swa_pool, swa_table = host_swa.to(device), host_swa_table.to(device)
    cmp_pool, cmp_table = host_cmp.to(device), host_cmp_table.to(device)
    device_query, device_sinks = query.to(device), sinks.to(device)
    selected = torch.cat(selections)

    def forward(query_slice, swa_pages, cmp_pages, sparse_ids, batches, window_lengths, compressed_lengths,
                remainders):
        offsets = torch.tensor([0, *batches], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        swa_lengths = torch.tensor(window_lengths, dtype=torch.int32, device=device)
        cmp_lengths = torch.tensor(compressed_lengths, dtype=torch.int32, device=device)
        cmp_residual = torch.tensor(remainders, dtype=torch.int32, device=device) if ratio == 2 else None
        meta = ops.sparse_flash_mla_metadata(offsets, swa_lengths, cmp_lengths, cmp_residual, HEADS, DIM,
                                             max(batches), max(window_lengths), max(compressed_lengths),
                                             TOPK, ratio, WINDOW)
        return ops.sparse_flash_mla(query_slice, swa_pool, swa_pages, offsets, swa_lengths, cmp_pool,
                                    cmp_pages, sparse_ids.to(device), cmp_lengths, cmp_residual,
                                    device_sinks, meta, scale, ratio, WINDOW).cpu().float()

    result = forward(device_query, swa_table, cmp_table, selected, widths, compact_swa_lengths, committed,
                     residual)
    distance = result - oracle
    if not torch.isfinite(result).all():
        raise ValueError("Native MLA returned non-finite values")
    errors = {"ratio": ratio, "query_widths": widths, "total_context_lengths": context,
              "max_abs_error": float(distance.abs().max()), "mean_abs_error": float(distance.abs().mean()),
              "oracle_abs_max": float(oracle.abs().max())}
    if signature is not None:
        atol, rtol = 1e-5, 0.01
        excess = ~torch.isclose(result, oracle, atol=atol, rtol=rtol)
        count = int(excess.sum())
        changed_rows = []
        for row in excess.flatten(1).any(dim=1).nonzero().flatten().tolist():
            head = int(excess[row].any(dim=1).nonzero().flatten()[0])
            observed, expected = result[row, head], oracle[row, head]
            channels = excess[row, head].nonzero().flatten().tolist()
            changed_rows.append({
                "row": row, "head": head,
                "observed_marker_sum": float(observed.sum()),
                "expected_marker_sum": float(expected.sum()),
                "unexpected_nonzero_markers": int(((expected == 0) & (observed != 0)).sum()),
                "missing_nonzero_markers": int(((expected != 0) & (observed == 0)).sum()),
                "changed_channels": [
                    {"channel": channel, "observed": float(observed[channel]), "expected": float(expected[channel])}
                    for channel in channels[:8]
                ],
            })
        zero_support = {}
        if check_zero_residue:
            swa_pool.zero_()
            cmp_pool.zero_()
            erased = forward(device_query, swa_table, cmp_table, selected, widths, compact_swa_lengths,
                             committed, residual)
            swa_pool.copy_(host_swa)
            cmp_pool.copy_(host_cmp)
            repeated = forward(device_query, swa_table, cmp_table, selected, widths, compact_swa_lengths,
                               committed, residual)
            zero_support = {
                "nonzero_elements_after_erasing_both_caches": int(torch.count_nonzero(erased)),
                "max_abs_after_erasing_both_caches": float(erased.abs().max()),
                "marker_pass_exactly_repeatable": torch.equal(result, repeated),
            }
        return {**errors, "signature": signature, "tolerance": {"absolute": atol, "relative": rtol},
                "out_of_tolerance_by_row": excess.flatten(1).sum(dim=1).tolist(),
                "changed_rows": changed_rows, **zero_support,
                "out_of_tolerance_elements": count, "passed": count == 0}
    print(json.dumps(errors), flush=True)
    if diagnose:
        absolute_ends = torch.tensor([end - width + row + 1 for end, width in zip(context, widths, strict=True)
                                      for row in range(width)], dtype=torch.int32)
        explicitly_masked = selected.masked_fill(selected >= absolute_ends[:, None, None] // ratio, -1)
        masked_result = forward(device_query, swa_table, cmp_table, explicitly_masked, widths,
                                compact_swa_lengths, committed, residual)
        single = []
        for seq, width in enumerate(widths):
            start = sum(widths[:seq])
            for row in range(width):
                offset = start + row
                end = int(absolute_ends[offset])
                single.append(forward(device_query[offset:offset+1], swa_table[seq:seq+1], cmp_table[seq:seq+1],
                                      explicitly_masked[offset:offset+1], [1],
                                      [compact_swa_lengths[seq] - width + row + 1], [end // ratio], [end % ratio]))
        variants = {"batched": result, "batched_explicit_indices": masked_result, "one_query_per_call": torch.cat(single)}
        detail = {}
        for name, observed in variants.items():
            delta = (observed - oracle).abs()
            excess = ~torch.isclose(observed, oracle, atol=0.002, rtol=0.006)
            detail[name] = {
                "max_abs_error_by_row": delta.flatten(1).amax(dim=1).tolist(),
                "out_of_tolerance_by_row": excess.flatten(1).sum(dim=1).tolist(),
                "out_of_tolerance_elements": int(excess.sum()),
            }
        return {**errors, "diagnostics": detail, "passed": detail["batched"]["out_of_tolerance_elements"] == 0}
    torch.testing.assert_close(result, oracle, atol=0.002, rtol=0.006)
    return {**errors, "tolerance": {"absolute": 0.002, "relative": 0.006}, "passed": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binding", type=Path, nargs="?")
    cli.add_argument("--validate-geometry", action="store_true")
    cli.add_argument("--diagnose", action="store_true")
    cli.add_argument("--support-audit", action="store_true",
                     help="Use uniform scores and audit markers separately for sliding and compressed keys")
    cli.add_argument("--check-zero-residue", action="store_true",
                     help="Erase both caches in place between two identical marker calls")
    args = cli.parse_args()
    if args.check_zero_residue and not args.support_audit:
        cli.error("--check-zero-residue requires --support-audit")
    torch.set_num_threads(1)
    variants = ("swa", "compressed") if args.support_audit else (None,)
    shapes = [(ratio, widths, signature) for ratio in (1, 2) for widths in ([1, 1], [3, 5])
              for signature in variants]
    if args.validate_geometry:
        records = [case(ratio, widths, None, "cpu", signature=signature) for ratio, widths, signature in shapes]
        print(json.dumps({"scope": "CPU cache geometry and FP32 oracle", "cases": records}))
        raise SystemExit(0)
    if args.binding is None:
        cli.error("a native binding is needed for a device test")
    import torch_npu  # noqa: F401

    if torch.npu.device_count() != 1:
        raise ValueError("Expected exactly one assigned logical NPU")
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.binding.resolve(strict=True)))
    ops = torch.ops.xllm_kernel
    ops.prepare_ascendc_v41_mla()
    device = torch.device("npu:0")
    records = [case(ratio, widths, ops, device, args.diagnose, signature, args.check_zero_residue)
               for ratio, widths, signature in shapes]
    scope = ("Uniform-logit visibility audit for sliding and compressed keys" if args.support_audit else
             "Nonconstant paged attention with mixed prefixes and independent causal reference")
    print(json.dumps({"scope": scope,
                      "binding_sha256": hashlib.sha256(args.binding.read_bytes()).hexdigest(), "cases": records}))
    raise SystemExit(0 if all(row["passed"] for row in records) else 1)
