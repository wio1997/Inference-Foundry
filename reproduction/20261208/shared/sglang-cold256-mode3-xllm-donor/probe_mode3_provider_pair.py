"""Compare the two installed native mode-3 QLI providers on common operands."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch


ROWS = 2048
TOPK = 512
PAGE = 128
GLOBALS = (16384, 131072, 262144)
XLLM_BRIDGE = "9c697711601be21d5286ffcb103ab6d8d1648bc8091060f79f2c1fca69601fb0"
SGLANG_BINDING = "8492f4c7d12b7a6e02e5f3fbb83233b987c0cfb486fc66e8de1fbcbaddc701ea"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def create(path):
    prng = torch.Generator().manual_seed(661216)
    pages = ((max(GLOBALS) - 6144) // 2 + PAGE - 1) // PAGE
    shapes = {"q": (ROWS, 32, 128), "key": (pages + 1, PAGE, 1, 128)}
    data = {name: torch.randint(-32, 33, shape, generator=prng, dtype=torch.int8)
            for name, shape in shapes.items()}
    data["weights"] = (torch.randn((ROWS, 32), generator=prng) * .04).half()
    data["q_scale"] = (.04 + torch.rand((ROWS, 32), generator=prng) * .01).half()
    data["key_scale"] = (.04 + torch.rand((pages + 1, PAGE, 1), generator=prng) * .01).half()
    data["table"] = (1 + torch.randperm(pages, generator=prng)).to(torch.int32).reshape(1, -1)
    torch.save(data, path)
    print(json.dumps({"fixture_sha256": digest(path), "shapes": {k: list(v.shape) for k, v in data.items()}}))


def load(provider):
    import torch_npu  # Register the NPU backend.

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.empty(1, device="npu")
    if provider == "sglang":
        import a3_donor_bindings_g4
        from sglang.srt.hardware_backend.npu.utils import init_npu_backend

        assert digest(Path(a3_donor_bindings_g4.__file__)) == SGLANG_BINDING
        init_npu_backend()
        return a3_donor_bindings_g4.make_bindings()
    bridge = Path("/proof/probe-bridge/qli_v3_probe.so")
    assert digest(bridge) == XLLM_BRIDGE
    torch.ops.load_library(str(bridge))
    ops = torch.ops.xllm_kernel
    ops.prepare_ascendc_v41_indexer()

    def metadata(heads, key_heads, dim, topk, quant, *, batch_size, max_seqlen_k,
                 cu_seqlens_q, seqused_k, cmp_residual_k, max_seqlen_q,
                 layout_q, layout_k, mask_mode, cmp_ratio):
        assert (key_heads, quant, batch_size, layout_q, layout_k, mask_mode) == (1, 2, 1, "TND", "PA_BBND", 3)
        return ops.quant_lightning_indexer_v2_metadata_va(
            cu_seqlens_q, seqused_k, cmp_residual_k, heads, dim, topk,
            max_seqlen_q, max_seqlen_k, cmp_ratio,
        )

    def score(query, key, weights, q_scale, k_scale, topk, quant, *, block_table,
              metadata, candidate_mode, candidate_topk_blocks, candidate_block_size,
              cu_seqlens_q, seqused_k, cmp_residual_k, max_seqlen_q,
              layout_q, layout_k, mask_mode, cmp_ratio):
        assert (quant, layout_q, layout_k, mask_mode, candidate_mode) == (2, "TND", "PA_BBND", 3, 3)
        return ops.quant_lightning_indexer_v3(
            query, key, weights, q_scale, k_scale, cu_seqlens_q, seqused_k,
            cmp_residual_k, block_table, metadata, None, None, topk,
            max_seqlen_q, cmp_ratio, candidate_mode, candidate_topk_blocks,
            candidate_block_size,
        )

    return SimpleNamespace(qli=score, qli_metadata=metadata)


def benchmark(fixture, provider, report, outputs):
    op = load(provider)
    source = torch.load(fixture, weights_only=True, map_location="cpu")
    d = {key: value.npu() for key, value in source.items()}
    device = d["q"].device
    cu = torch.tensor([0, ROWS], device=device, dtype=torch.int32)
    candidates = {}
    records = []
    for end in GLOBALS:
        # Production diagnostic samples on the first attention-TP rank:
        # the first 2048 of the 8192 query rows end 6144 before global_end.
        causal = end - 6144
        compressed, residual = divmod(causal, 2)
        seq = torch.tensor([compressed], device=device, dtype=torch.int32)
        rem = torch.tensor([residual], device=device, dtype=torch.int32)
        geometry = dict(cu_seqlens_q=cu, seqused_k=seq, cmp_residual_k=rem,
                        max_seqlen_q=ROWS, layout_q="TND", layout_k="PA_BBND",
                        mask_mode=3, cmp_ratio=2)
        metadata = op.qli_metadata(32, 1, 128, TOPK, 2, batch_size=1,
                                   max_seqlen_k=compressed, **geometry)

        def invoke():
            return op.qli(d["q"], d["key"], d["weights"], d["q_scale"], d["key_scale"], TOPK, 2,
                          block_table=d["table"], metadata=metadata, candidate_mode=3,
                          candidate_topk_blocks=2048, candidate_block_size=8, **geometry)[0]

        first = invoke()
        assert first.shape == (ROWS, 1, TOPK) and first.dtype == torch.int32
        for _ in range(2):
            invoke()
        first_cpu = first.cpu()
        repeat_equal = torch.equal(first_cpu, invoke().cpu())
        times = []
        for _ in range(4):
            torch.npu.synchronize()
            start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(4):
                invoke()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) / 4)
        assert all(t > 0 for t in times)
        candidates[str(end)] = first_cpu
        records.append({"global_end": end, "leader_causal_end": causal, "compressed_keys": compressed,
                        "device_ms": times, "median_ms": median(times), "repeat_order_equal": repeat_equal})
    torch.save(candidates, outputs)
    report.write_text(json.dumps({
        "provider": provider, "fixture_sha256": digest(fixture), "indices_sha256": digest(outputs),
        "device_name": torch.npu.get_device_name(0), "mode": 3, "ratio": 2, "query_rows": ROWS, "cases": records,
    }, indent=2) + "\n")


def chronological(raw, end):
    positions = torch.arange(end - ROWS, end, dtype=torch.int32).view(ROWS, 1, 1)
    valid = (raw >= 0) & (raw < ((positions + 1) // 2))
    sentinel = torch.iinfo(torch.int32).max
    values = torch.where(valid, raw, sentinel).sort(dim=-1).values
    return torch.where(values == sentinel, -1, values)


def summarize(directory, output):
    order = ("sglang-a", "xllm-a", "xllm-b", "sglang-b")
    reports = {name: json.loads((directory / f"{name}.json").read_bytes()) for name in order}
    indices = {name: torch.load(directory / f"{name}.pt", weights_only=True, map_location="cpu")
               for name in order}
    assert len({r["fixture_sha256"] for r in reports.values()}) == 1
    results = []
    for i, end in enumerate(GLOBALS):
        raw = {name: d[str(end)] for name, d in indices.items()}
        normalized = {name: chronological(val, end - 6144) for name, val in raw.items()}
        direct = normalized["sglang-a"] != normalized["xllm-a"]
        timings = {provider: median(reports[f"{provider}-{arm}"]["cases"][i]["median_ms"]
                                    for arm in ("a", "b")) for provider in ("sglang", "xllm")}
        assert all(reports[name]["cases"][i]["global_end"] == end for name in order)
        results.append({
            "global_end": end, "median_device_ms": timings,
            "xllm_speed_multiple": timings["sglang"] / timings["xllm"],
            "raw_order_bitwise_equal": torch.equal(raw["sglang-a"], raw["xllm-a"]),
            "different_finalized_entries": int(direct.sum().item()),
            "different_finalized_rows": int(direct.any(dim=-1).sum().item()),
            "repeat_finalized_equal": {k: torch.equal(normalized[k+"-a"], normalized[k+"-b"])
                                       for k in ("sglang", "xllm")},
        })
    output.write_text(json.dumps({
        "scope": "Single logical 910C and shared synthetic operands. Native scoring only, ABBA by container.",
        "fixture_sha256": reports["sglang-a"]["fixture_sha256"],
        "cases": results, "raw_reports": reports,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    g = command.add_parser("generate")
    g.add_argument("fixture", type=Path)
    run = command.add_parser("run")
    run.add_argument("fixture", type=Path)
    run.add_argument("provider", choices=("sglang", "xllm"))
    run.add_argument("report", type=Path)
    run.add_argument("outputs", type=Path)
    s = command.add_parser("summarize")
    s.add_argument("directory", type=Path)
    s.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "generate":
        create(args.fixture)
    elif args.action == "run":
        benchmark(args.fixture, args.provider, args.report, args.outputs)
    else:
        summarize(args.directory, args.output)
