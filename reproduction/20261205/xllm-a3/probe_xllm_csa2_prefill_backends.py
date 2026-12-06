"""Compare CSA2 prefill contractions using the 910C service's visible keys."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu

from probe_xllm_csa2_triton_integration import load, stats


def load_donor(path):
    spec = importlib.util.spec_from_file_location("csa2_prefill_triton", path)
    donor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(donor)
    return donor.flash_mla_sparse_fwd


def contraction_methods(source, donor, q, keys, positions, key_positions, topk, sinks):
    scale = q.size(-1) ** -0.5
    selected_tile = 32
    dense_tile = min(256, (1 << 25) // (q.size(1) * keys.size(0)))
    offsets = torch.arange(128, device=q.device)
    first_key_position = key_positions[0]

    def visible_indices(query_slice):
        window_indices = source["_window_visible_idxs"](positions[query_slice], key_positions, 128)
        return torch.cat((window_indices, topk[query_slice]), dim=-1)

    def run_dense():
        out = torch.empty_like(q)
        keys_fp32 = keys.float()
        for start in range(0, len(q), dense_tile):
            tile = slice(start, start + dense_tile)
            mask = source["_picked_row_mask"](visible_indices(tile), keys.size(0))
            out[tile] = source["_csa2_prefill_weighted_attention"](q[tile], keys_fp32, mask, scale, sinks)
        return out

    def run_selected():
        out = torch.empty_like(q)
        for start in range(0, len(q), selected_tile):
            tile = slice(start, start + selected_tile)
            out[tile] = source["_csa2_selected_prefill_tile"](
                q[tile], keys, positions[tile], first_key_position, offsets, topk[tile], scale, sinks
            )
        return out

    def sorted_indices(query_slice):
        visible = positions[query_slice, None] - offsets.numel() + 1 + offsets
        window = torch.where(visible >= 0, visible - first_key_position, -1)
        columns = torch.cat((window, topk[query_slice]), dim=-1).sort(dim=-1).values
        valid = (columns >= 0) & (columns < keys.size(0))
        valid[:, 1:] &= columns[:, 1:] != columns[:, :-1]
        return columns, valid

    def run_fused():
        out = torch.empty_like(q)
        for start in range(0, len(q), selected_tile):
            tile = slice(start, start + selected_tile)
            columns, valid = sorted_indices(tile)
            empty = ~valid.any(dim=-1, keepdim=True)
            safe = torch.where(valid, columns, 0)
            selected = keys.index_select(0, safe.flatten()).reshape(*safe.shape, keys.size(-1))
            vector, lse = torch_npu.npu_fused_infer_attention_score(
                q[tile].unsqueeze(2), selected.unsqueeze(1), selected.unsqueeze(1),
                atten_mask=(~(valid | empty)).contiguous(), num_heads=q.size(1), num_key_value_heads=1,
                input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535,
                softmax_lse_flag=True,
            )
            weight = torch.sigmoid(lse.reshape(safe.size(0), q.size(1)) - sinks)
            out[tile] = torch.where(empty.unsqueeze(-1), 0, vector.squeeze(2).float() * weight.unsqueeze(-1))
        return out

    def run_donor():
        out = torch.empty_like(q)
        for start in range(0, len(q), 1024):
            tile = slice(start, start + 1024)
            columns, valid = sorted_indices(tile)
            indices = torch.where(valid, columns, -1).to(torch.int32).contiguous()
            out[tile] = donor(q[tile], keys, indices, scale, attn_sink=sinks)[0]
        return out

    return {"dense": (run_dense, dense_tile), "selected": (run_selected, selected_tile),
            "fused": (run_fused, selected_tile), "donor": (run_donor, 1024)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("donor", type=Path)
    args = parser.parse_args()
    reference = load(args.baseline, {
        "_csa2_prefill_weighted_attention", "_csa2_prefill_probabilities_",
        "_csa2_selected_prefill_tile", "_picked_row_mask", "_window_visible_idxs",
    })
    donor = load_donor(args.donor)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(703019)
    device = torch.device("npu:0")
    for rows, capacity, previous in (
        (513, 4096, 0), (2048, 8192, 8192),
        (8192, 16384, 24576), (8192, 32768, 24576),
    ):
        column_count = 128 + rows + capacity
        q = torch.randn((rows, 16, 512), device=device, dtype=torch.bfloat16).mul_(0.25)
        keys = torch.randn((column_count, 512), device=device, dtype=torch.bfloat16).mul_(0.25)
        positions = torch.arange(previous, previous + rows, device=device)
        key_positions = torch.arange(previous - 128, previous + rows, device=device)
        keys[:max(128 - previous, 0)].zero_()
        ratio = 2 if capacity < 32768 else 1
        prefix = ((positions + 1) // ratio).clamp(max=capacity).unsqueeze(1)
        topk = torch.randint(capacity, (rows, 512), device=device) % prefix.clamp_min(1)
        topk = torch.where(prefix > 0, topk + 128 + rows, -1)
        topk[:, 1] = topk[:, 0]
        topk[:, 2] = -1
        topk[:, 3] = column_count
        topk[::11, 250:] = -1
        sinks = torch.randn((16,), device=device, dtype=torch.float32).mul_(0.5)
        methods = contraction_methods(reference, donor, q, keys, positions, key_positions, topk, sinks)
        expected = methods["dense"][0]()
        measurements = {}
        for name, (run, tile) in methods.items():
            actual = run()
            torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.002)
            error = (actual.float() - expected.float()).abs().max().item()
            del actual
            measurements[name] = {"query_tile": tile, "max_abs_bf16_error": error, **stats(run)}
        print(json.dumps({"query_rows": rows, "compressed_capacity": capacity,
                          "previous_tokens": previous, "compression_ratio": ratio,
                          "measurements": measurements}), flush=True)


if __name__ == "__main__":
    main()
