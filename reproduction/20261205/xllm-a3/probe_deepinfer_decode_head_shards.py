"""Compare one 16-head shard and the full 64-head packed decode kernel."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


def packed_cache(blocks, kind, generator):
    page_size = 128
    rows = blocks * page_size
    if kind == "fp8":
        values = (torch.randn(rows, 512, generator=generator) * 0.5).to(torch.float8_e4m3fn)
        scales = torch.full((rows, 16), 127, dtype=torch.uint8)
        data = values.view(torch.uint8)
        reference = values.float()
    else:
        codes = torch.randint(0, 16, (rows, 512), generator=generator, dtype=torch.uint8)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        data = codes[:, 0::2] | (codes[:, 1::2] << 4)
        reference = levels[codes.long()] / 8
        scales = torch.full((rows, 32), 0x20, dtype=torch.uint8)
    return torch.cat((data, scales), dim=-1).view(blocks, page_size, 1, -1), reference


def test_fixture(rows, cmp_kind, generator):
    query = (torch.randn(rows, 64, 512, generator=generator) * 0.5).bfloat16()
    sink = torch.linspace(-0.8, 0.9, 64)
    swa, swa_ref = packed_cache(8, "fp8", generator)
    swa_indices = torch.stack([torch.randperm(len(swa_ref), generator=generator)[:128].sort().values for _ in range(rows)]).int()
    cmp, cmp_indices = None, None
    indexed = swa_ref[swa_indices.long()]
    if cmp_kind is not None:
        cmp, cmp_ref = packed_cache(32, cmp_kind, generator)
        cmp_indices = torch.stack([torch.randperm(len(cmp_ref), generator=generator)[:512].sort().values for _ in range(rows)]).int()
        indexed = torch.cat((indexed, cmp_ref[cmp_indices.long()]), dim=1)
    scale = 512 ** -0.5
    scores = torch.einsum("rhd,rkd->rhk", query.float(), indexed) * scale
    probs = (scores - torch.logaddexp(scores.logsumexp(-1), sink).unsqueeze(-1)).exp()
    expected = torch.einsum("rhk,rkd->rhd", probs, indexed)
    return query, sink, swa, swa_indices, cmp, cmp_indices, scale, expected


def verify_npu(module, rows, cmp_kind, seed):
    device = torch.device("npu:0")
    query, sink, swa, swa_indices, cmp, cmp_indices, scale, expected = test_fixture(
        rows, cmp_kind, torch.Generator().manual_seed(seed)
    )
    query, sink, swa, swa_indices = (value.to(device) for value in (query, sink, swa, swa_indices))
    if cmp is not None:
        cmp, cmp_indices = cmp.to(device), cmp_indices.to(device)
    layout = {}
    def launch(q, s):
        return module.decode_mla_mqa_sparse(
            q, swa, 512, swa_indices, None, scale, attn_sink=s, key_cache_extra=cmp,
            indices_in_kvcache_extra=cmp_indices, backend_metadata=layout,
        )

    full_args = query, sink
    shard_args = [(query[:, offset:offset + 16].contiguous(), sink[offset:offset + 16].contiguous())
                  for offset in range(0, 64, 16)]
    full, _ = launch(*full_args)
    shards = torch.cat([launch(*args)[0] for args in shard_args], dim=1)
    full_out, sharded_out = full.cpu().float(), shards.cpu().float()
    torch.testing.assert_close(full_out, expected, atol=0.006, rtol=0.006)
    torch.testing.assert_close(sharded_out, expected, atol=0.006, rtol=0.006)
    torch.testing.assert_close(sharded_out, full_out, atol=0.003, rtol=0.003)
    samples = {"64": [], "16": []}
    for order in (("64", "16"), ("16", "64"), ("64", "16"), ("16", "64")):
        for name in order:
            args = full_args if name == "64" else shard_args[0]
            torch.npu.synchronize()
            start = perf_counter()
            for _ in range(5):
                launch(*args)
            torch.npu.synchronize()
            samples[name].append(round((perf_counter() - start) * 200, 4))
    return {"query_rows": rows, "compressed_kv": cmp_kind, "medians_ms": {k: median(v) for k, v in samples.items()},
            "samples_ms": samples, "max_abs_shard_difference": (full_out - sharded_out).abs().max().item(),
            "max_abs_full_vs_oracle": (full_out - expected).abs().max().item(),
            "max_abs_shards_vs_oracle": (sharded_out - expected).abs().max().item(),
            "equivalent_outputs_bitwise": torch.equal(full_out, sharded_out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attention_decode", type=Path)
    parser.add_argument("report", type=Path)
    params = parser.parse_args()
    import torch_npu  # noqa: F401

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    spec = importlib.util.spec_from_file_location("frozen_attention_decode", params.attention_decode)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    cases = [verify_npu(backend, rows, kind, 9000 + rows) for rows in (5, 20) for kind in (None, "fp4")]
    report = {"scope": "Single die, synthetic packed SWA and CSA. No projections, communication, or full-model claim.",
              "cases": cases}
    params.report.write_text(json.dumps(report, indent=2) + "\n")
