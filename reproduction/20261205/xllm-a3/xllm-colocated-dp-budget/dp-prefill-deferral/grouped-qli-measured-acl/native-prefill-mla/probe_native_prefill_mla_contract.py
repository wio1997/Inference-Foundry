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


def case(ratio, widths, ops, device):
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
        return {"ratio": ratio, "query_widths": widths, "cache_round_trip_exact": True,
                "oracle_abs_max": float(oracle.abs().max())}
    swa_pool, swa_table = host_swa.to(device), host_swa_table.to(device)
    cmp_pool, cmp_table = host_cmp.to(device), host_cmp_table.to(device)
    offsets = torch.tensor([0, widths[0], sum(widths)], dtype=torch.int32, device=device)
    swa_lengths = torch.tensor(compact_swa_lengths, dtype=torch.int32, device=device)
    cmp_lengths = torch.tensor(committed, dtype=torch.int32, device=device)
    cmp_residual = torch.tensor(residual, dtype=torch.int32, device=device) if ratio == 2 else None
    meta = ops.sparse_flash_mla_metadata(offsets, swa_lengths, cmp_lengths, cmp_residual, HEADS, DIM,
                                         max(widths), max(compact_swa_lengths), max(committed), TOPK, ratio, WINDOW)
    result = ops.sparse_flash_mla(query.to(device), swa_pool, swa_table, offsets, swa_lengths, cmp_pool,
                                 cmp_table, torch.cat(selections).to(device), cmp_lengths, cmp_residual,
                                 sinks.to(device), meta, scale, ratio, WINDOW).cpu().float()
    distance = result - oracle
    if not torch.isfinite(result).all():
        raise ValueError("Native MLA returned non-finite values")
    errors = {"ratio": ratio, "query_widths": widths, "total_context_lengths": context,
              "max_abs_error": float(distance.abs().max()), "mean_abs_error": float(distance.abs().mean()),
              "oracle_abs_max": float(oracle.abs().max())}
    print(json.dumps(errors), flush=True)
    torch.testing.assert_close(result, oracle, atol=0.002, rtol=0.006)
    return {**errors, "tolerance": {"absolute": 0.002, "relative": 0.006}, "passed": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binding", type=Path, nargs="?")
    cli.add_argument("--validate-geometry", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.validate_geometry:
        records = [case(ratio, widths, None, "cpu") for ratio in (1, 2) for widths in ([1, 1], [3, 5])]
        print(json.dumps({"scope": "CPU cache geometry and nonconstant FP32 oracle", "cases": records}))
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
    records = [case(ratio, widths, ops, device) for ratio in (1, 2) for widths in ([1, 1], [3, 5])]
    print(json.dumps({"scope": "Nonconstant paged attention with mixed prefixes and independent causal reference",
                      "binding_sha256": hashlib.sha256(args.binding.read_bytes()).hexdigest(), "cases": records}))
