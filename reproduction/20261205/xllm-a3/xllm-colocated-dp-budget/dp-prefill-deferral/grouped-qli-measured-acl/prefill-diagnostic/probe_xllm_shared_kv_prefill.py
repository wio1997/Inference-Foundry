"""Test dense fused attention with one copy of the visible CSA2 key storage."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch


def fused_shared_keys(query, keys, keep, scale, sinks, *, fused):
    """Keep BF16 keys shared across query rows and apply the original sink mass."""
    rows, heads, width = query.shape
    q = query.transpose(0, 1).contiguous().unsqueeze(0)
    kv = keys.view(1, 1, keys.size(0), width)
    empty = ~keep.any(dim=-1, keepdim=True)
    dummy_column = torch.arange(keys.size(0), device=keys.device) == 0
    masked = ~(keep | (empty & dummy_column))
    output, lse = fused(
        q, kv, kv, atten_mask=masked.contiguous(), num_heads=heads, num_key_value_heads=1,
        input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535,
        softmax_lse_flag=True,
    )
    output = output[0].transpose(0, 1)
    if sinks is not None:
        mass = torch.sigmoid(lse.reshape(heads, rows).T.float() - sinks)
        output = output.float() * mass.unsqueeze(-1)
    return output.masked_fill(empty.unsqueeze(-1), 0).to(query.dtype)


def cpu_cases():
    rng = torch.Generator().manual_seed(15443)
    rows, heads, width, key_count = 7, 4, 32, 163
    q = torch.randn(rows, heads, width, generator=rng).bfloat16()
    keys = torch.randn(key_count, width, generator=rng).bfloat16()
    keep = torch.rand(rows, key_count, generator=rng) > 0.65
    keep[1].zero_()
    keep[2, 0] = False
    scale = width ** -0.5
    for use_sinks in (False, True):
        sinks = torch.randn(heads, generator=rng) if use_sinks else None

        def fused(query, kv1, kv2, **spec):
            assert query.shape == (1, heads, rows, width)
            assert kv1 is kv2 and kv1.shape == (1, 1, key_count, width)
            scores = query[0].float() @ kv1[0, 0].float().T * spec["scale"]
            scores.masked_fill_(spec["atten_mask"], -torch.inf)
            out = torch.softmax(scores, dim=-1) @ kv2[0, 0].float()
            return out[None].bfloat16(), torch.logsumexp(scores, dim=-1)[None, :, :, None]

        expect = torch.einsum("qhd,kd->qhk", q.float(), keys.float()) * scale
        expect.masked_fill_(~keep[:, None], -torch.inf)
        safe_lse = torch.logsumexp(expect, dim=-1)
        denominator = safe_lse if sinks is None else torch.logaddexp(safe_lse, sinks)
        denominator = denominator.masked_fill(~keep.any(dim=1, keepdim=True), 0)
        weights = torch.exp(expect - denominator.unsqueeze(-1))
        reference = torch.einsum("qhk,kd->qhd", weights, keys.float()).bfloat16()
        output = fused_shared_keys(q, keys, keep, scale, sinks, fused=fused)
        assert torch.count_nonzero(output[1]) == 0
        torch.testing.assert_close(reference, output, atol=0.003, rtol=0.02)
        print(json.dumps({"mode": "cpu", "sink": use_sinks, "one_shared_key_buffer": True,
                          "empty_row_exact": True, "max_bf16_difference": float((output.float() - reference.float()).abs().max())}))


def device_cases(attention):
    import torch_npu
    from probe_xllm_csa2_triton_integration import load

    visible = torch.npu.device_count()
    if visible != 1:
        raise RuntimeError(f"Expected one leased logical device, got {visible}")
    torch.npu.set_device(0)
    torch.npu.manual_seed(91801)
    source = load(attention, {"_csa2_prefill_weighted_attention", "_csa2_prefill_probabilities_",
                               "_window_visible_idxs", "_picked_row_mask"})
    scale, width, heads, window = 512 ** -0.5, 512, 16, 128
    for rows, prefix, capacity, ratio in ((2048, 8192, 8192, 2), (8192, 0, 4096, 2),
                                           (8192, 24576, 16384, 2), (8192, 24576, 32768, 1)):
        cols = rows + window + capacity
        q = torch.randn((rows, heads, width), device="npu:0", dtype=torch.bfloat16).mul_(0.25)
        keys = torch.randn((cols, width), device="npu:0", dtype=torch.bfloat16).mul_(0.25)
        key_pos = torch.arange(prefix - window, prefix + rows, device=q.device)
        positions = torch.arange(prefix, prefix + rows, device=q.device)
        committed = ((positions + 1) // ratio).clamp(max=capacity).unsqueeze(1)
        selected = torch.randint(capacity, (rows, 512), device=q.device) % committed.clamp_min(1)
        selected = torch.where(committed > 0, selected + rows + window, -1)
        selected[:, 1] = selected[:, 0]
        selected[::5, 2] = -1
        selected[::17, 3] = cols
        sinks = torch.linspace(-0.75, 0.75, heads, device=q.device)

        def execute(use_fused, chunk):
            output = torch.empty_like(q)
            key_fp32 = None if use_fused else keys.float()
            for start in range(0, rows, chunk):
                end = min(rows, start + chunk)
                local = slice(start, end)
                window_idx = source["_window_visible_idxs"](positions[local], key_pos, window)
                keep = source["_picked_row_mask"](torch.cat((window_idx, selected[local]), dim=-1), cols)
                if use_fused:
                    result = fused_shared_keys(q[local], keys, keep, scale, sinks,
                                               fused=torch_npu.npu_fused_infer_attention_score)
                else:
                    result = source["_csa2_prefill_weighted_attention"](q[local], key_fp32, keep, scale, sinks)
                output[local].copy_(result)
            return output

        def timed(use_fused, chunk):
            durations, extra = [], []
            for _ in range(3):
                torch.npu.reset_peak_memory_stats()
                start_bytes = torch.npu.memory_allocated()
                start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                start.record()
                measured = execute(use_fused, chunk)
                end.record()
                torch.npu.synchronize()
                durations.append(start.elapsed_time(end))
                extra.append(torch.npu.max_memory_allocated() - start_bytes)
                del measured
            return {"ms": median(durations), "samples_ms": durations, "peak_extra_bytes": max(extra)}

        baseline_tile = min(256, (1 << 25) // (heads * cols))
        base = execute(False, baseline_tile)
        output = execute(True, 256)
        torch.testing.assert_close(output, base, atol=0.002, rtol=0.015)
        print(json.dumps({
            "query_rows": rows, "previous_tokens": prefix, "compressed_capacity": capacity,
            "compression_ratio": ratio, "baseline_tile": baseline_tile,
            "max_abs_bf16_difference": float((base.float() - output.float()).abs().max().cpu()),
            "dense": timed(False, baseline_tile), "fused_shared_kv": timed(True, 256),
        }), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--attention", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.attention is None:
        cpu_cases()
    else:
        with torch.inference_mode():
            device_cases(args.attention)
