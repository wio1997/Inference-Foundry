"""Compare logical BF16 assembly with direct packed CA reads on Ascend 910C."""

import argparse
import json
import statistics


def physical_lookup(segments, total, block_size, num_blocks, zero_slot):
    """Build the load plan's exact logical-to-physical token map.

    A nonnegative zero_slot points to a physical zero record. The value -2
    denotes a synthetic zero record accounted for by the normalizer.
    """
    if zero_slot != -2 and not 0 <= zero_slot < num_blocks * block_size:
        raise ValueError("Zero-filled token requires a physical slot or the zero marker")
    slots = [None] * total
    for block, begin, end, first in segments:
        if not (-1 <= block < num_blocks and 0 <= begin < end <= block_size):
            raise ValueError("Invalid source range")
        if first < 0 or first + end - begin > total:
            raise ValueError("Invalid destination range")
        for offset in range(end - begin):
            logical = first + offset
            if slots[logical] is not None:
                raise ValueError("Overlapping destination ranges")
            physical = zero_slot if block == -1 else block * block_size + begin + offset
            if block != -1 and physical == zero_slot:
                raise ValueError("A source range overlaps the zero-filled token")
            slots[logical] = physical
    if any(slot is None for slot in slots):
        raise ValueError("Destination rows must be fully initialized")
    return slots


def merge_lse(swa, ca, sink, swa_present, ca_present, zero_count=None, fused=False):
    import torch

    swa_out, swa_lse = swa
    ca_out, ca_lse = ca
    swa_lse = swa_lse.masked_fill(~swa_present[:, None], -torch.inf)
    ca_lse = ca_lse.masked_fill(~ca_present[:, None], -torch.inf)
    lse = torch.logaddexp(swa_lse, ca_lse)
    present = swa_present | ca_present
    if zero_count is not None:
        # Each selected zero row has logit zero and adds one to the
        # softmax denominator without contributing to the output.
        lse = torch.logaddexp(lse, zero_count.float().log()[:, None])
        present = present | (zero_count > 0)
    denominator = torch.logaddexp(lse, sink)
    swa_weight = torch.exp(swa_lse - denominator)
    ca_weight = torch.exp(ca_lse - denominator)
    if fused:
        from merge_physical_ca import merge_attention_values

        output = merge_attention_values(swa_out, ca_out, swa_weight, ca_weight)
    else:
        swa_out = swa_out.masked_fill(~swa_present[:, None, None], 0)
        ca_out = ca_out.masked_fill(~ca_present[:, None, None], 0)
        output = (swa_out.float() * swa_weight.unsqueeze(-1) + ca_out.float() * ca_weight.unsqueeze(-1)).to(swa_out.dtype)
    return output, lse.masked_fill(~present[:, None], torch.inf)


def run_case(rows, compressed_tokens, block_size, layout, logical_zero, fused_merge, compare_native_swa):
    import torch
    from deepinfer.ascend_910c.ops.attention_decode import decode_mla_mqa_sparse
    from deepinfer.ascend_910c.ops.attention_prefill_packed import packed_dense_attention
    from deepinfer.model_executor.layers.attention_backend import prefill_attn_varlen_sparse
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import alloc_kv_cache
    from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
    from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache

    device = "npu:0"
    heads, dimension, window, topk = 64, 512, 128, 512
    blocks = compressed_tokens // block_size
    # Reverse the physical page sequence, add a partial page, and keep one
    # actual zero-fill row as well as right-padded attention indices.
    segments = [(blocks, 3, block_size, 0)]
    total = block_size - 3
    for physical in range(blocks - 1, -1, -1):
        segments.append((physical, 0, block_size, total))
        total += block_size
    segments.append((-1, 0, 1, total))
    total += 1
    physical_blocks = blocks + (1 if logical_zero else 2)
    zero_slot = -2 if logical_zero else (blocks + 1) * block_size
    mapping = torch.tensor(physical_lookup(segments, total, block_size, physical_blocks, zero_slot),
                           dtype=torch.int32, device=device)
    load_plan = torch.tensor(segments, dtype=torch.int32, device=device)
    packed = alloc_kv_cache(layout, physical_blocks, block_size, device=device)
    physical_values = torch.randn((physical_blocks * block_size, dimension),
                                  dtype=torch.bfloat16, device=device)
    if not logical_zero:
        physical_values[zero_slot].zero_()
    store_kv_cache(physical_values, packed, torch.arange(physical_values.shape[0],
                                                         dtype=torch.int32, device=device), layout=layout)
    del physical_values

    q = torch.randn((rows, heads, dimension), dtype=torch.bfloat16, device=device)
    swa = torch.randn((rows + window, 1, dimension), dtype=torch.bfloat16, device=device)
    swa_slots = (torch.arange(rows, dtype=torch.int32, device=device)[:, None]
                 + torch.arange(window, dtype=torch.int32, device=device))
    ca_slots = torch.randint(total - 1, (rows, topk), dtype=torch.int32, device=device)
    ca_slots[::7, -19:] = -1
    ca_slots[::13] = -1
    ca_slots[1::17, 0] = total - 1
    swa_present = torch.ones(rows, dtype=torch.bool, device=device)
    ca_present = (ca_slots >= 0).any(dim=-1)
    sink = torch.linspace(-0.25, 0.25, heads, dtype=torch.float32, device=device)
    no_sink = torch.full_like(sink, -1e30)
    scale = dimension ** -0.5
    native_metadata = {}
    combined = torch.cat((swa_slots, torch.where(ca_slots >= 0, ca_slots + swa.shape[0], -1)), dim=1)

    def baseline():
        gathered = torch.empty((swa.shape[0] + total, 1, dimension), dtype=swa.dtype, device=device)
        gathered[:swa.shape[0]].copy_(swa)
        load_paged_kv_cache(packed, load_plan, total, out=gathered[swa.shape[0]:], layout=layout)
        return prefill_attn_varlen_sparse(q, gathered, combined, scale, attn_sink=sink)

    def direct(use_native_swa=False):
        physical = mapping.index_select(0, ca_slots.clamp_min(0).reshape(-1)).view_as(ca_slots)
        physical.masked_fill_(ca_slots < 0, -1)
        zero_count = None
        real_ca_present = ca_present
        if logical_zero:
            zero_count = (physical == -2).sum(dim=-1, dtype=torch.int32)
            real_ca_present = (physical >= 0).any(dim=-1)
            physical.clamp_min_(-1)
        if use_native_swa:
            swa_output, swa_lse = packed_dense_attention(q, swa, swa_slots, scale, None, None)
        else:
            swa_output, swa_lse = prefill_attn_varlen_sparse(q, swa, swa_slots, scale)
        ca_output, ca_lse = decode_mla_mqa_sparse(
            q, packed, dimension, physical, None, scale, no_sink, backend_metadata=native_metadata,
        )
        return merge_lse((swa_output, swa_lse), (ca_output, ca_lse), sink,
                         swa_present, real_ca_present, zero_count, fused_merge)

    expected, expected_lse = baseline()
    tests = {"direct": direct}
    if compare_native_swa:
        tests["direct_native_swa"] = lambda: direct(use_native_swa=True)
    checks = {}
    arms = [("gathered", baseline)]
    for name, run in tests.items():
        actual, actual_lse = run()
        checks[name] = {
            "output_max_abs": (expected.float() - actual.float()).abs().max().item(),
            "lse_max_abs": (expected_lse - actual_lse).abs().max().item(),
            "accepted": (torch.allclose(actual, expected, atol=2e-3, rtol=2e-2)
                         and torch.allclose(actual_lse, expected_lse, atol=1e-3, rtol=1e-4)),
        }
        if checks[name]["accepted"]:
            arms.append((name, run))
        del actual, actual_lse
    summary = {"rows": rows, "heads": heads, "dimension": dimension, "ca_topk": topk,
               "swa_tokens": window, "ca_tokens": total, "page_tokens": block_size,
               "packed_record_bytes": layout.bytes_per_token, "virtual_zero_rows": logical_zero,
               "fused_merge": fused_merge, "checks": checks,
               "accepted": all(check["accepted"] for check in checks.values())}
    if len(arms) == 1:
        print(json.dumps(summary), flush=True)
        return False
    del expected, expected_lse

    samples = {name: [] for name, _ in arms}
    for iteration in range(5):
        for name, run in (arms if iteration % 2 == 0 else arms[::-1]):
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            start.record()
            result = run()
            stop.record()
            torch.npu.synchronize()
            samples[name].append(start.elapsed_time(stop))
            del result
    summary["samples_ms"] = samples
    summary["median_ms"] = {name: statistics.median(values) for name, values in samples.items()}
    print(json.dumps(summary), flush=True)
    return summary["accepted"]


def main():
    import torch
    import torch_npu  # noqa: F401
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import V41_FORMAT, V41_FP4_FORMAT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[515, 2048], choices=[515, 2048, 8192])
    parser.add_argument("--logical-zero", action="store_true")
    parser.add_argument("--fused-merge", action="store_true")
    parser.add_argument("--ca-tokens", type=int, nargs="+")
    parser.add_argument("--layout", choices=("fp8", "fp4", "all"), default="all")
    parser.add_argument("--compare-native-swa", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(1612026)
    torch.npu.manual_seed(1612026)
    passes = []
    with torch.inference_mode():
        layouts = (("fp8", V41_FORMAT, 128), ("fp4", V41_FP4_FORMAT, 64))
        for name, layout, block_size in layouts:
            if args.layout not in ("all", name):
                continue
            for rows in args.rows:
                contexts = args.ca_tokens or [16384 if rows < 8192 else 32768]
                for context in contexts:
                    if context <= 512 or context % block_size:
                        parser.error("CA context must exceed 512 and align to the selected page size")
                    passes.append(run_case(rows, context, block_size, layout, args.logical_zero,
                                           args.fused_merge, args.compare_native_swa))
    if not all(passes):
        raise SystemExit(65)


if __name__ == "__main__":
    main()
