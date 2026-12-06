"""Compare tiled and untiled W8A8 routed experts with the native A3 provider."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu


@torch.inference_mode()
def probe():
    from xllm import xllm_export  # noqa: F401 - register native torch operations
    from xllm.python import initialize_runtime

    initialize_runtime()
    from xllm.python.kernels_npu.moe import grouped_moe_with_selected_experts

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    device = torch.device('npu:0')
    rng = torch.Generator().manual_seed(16790)
    width, intermediate, local_experts, total_experts, topk = 512, 256, 2, 8, 6

    def codes(shape):
        return torch.randint(-32, 33, shape, generator=rng, dtype=torch.int8).to(device)

    w13 = codes((local_experts, width, intermediate * 2))
    w2 = codes((local_experts, intermediate, width))
    s13 = torch.full((local_experts, intermediate * 2), 0.012, dtype=torch.float32, device=device)
    s2 = torch.full((local_experts, width), 0.015625, dtype=torch.bfloat16, device=device)

    def run(x, weights, ids):
        return grouped_moe_with_selected_experts(
            x, weights, ids, w13, w2, s13, s2, None, None, total_experts, 0, local_experts, 7.0
        )

    results = []
    for rows, tile, mode in [(16, 4, 'mixed'), (65, 16, 'mixed'), (65, 16, 'all_remote'), (65, 16, 'remote_tile')]:
        x = (torch.randn(rows, width, generator=rng) * 0.25).to(device=device, dtype=torch.bfloat16)
        weights = torch.softmax(torch.randn(rows, topk, generator=rng), dim=-1).to(device=device, dtype=torch.bfloat16)
        ids = (torch.arange(topk)[None, :] + torch.arange(rows)[:, None]) % total_experts
        if mode == 'all_remote':
            ids[:] = torch.arange(local_experts, total_experts)
        if mode == 'remote_tile':
            ids[:tile] = torch.arange(local_experts, total_experts)
        ids = ids.to(device=device, dtype=torch.int32)
        full = run(x, weights, ids).cpu()
        pieces = torch.cat([run(x[i:i + tile], weights[i:i + tile], ids[i:i + tile])
                            for i in range(0, rows, tile)], dim=0).cpu()
        torch.testing.assert_close(pieces, full, rtol=0, atol=0)
        if mode == 'all_remote':
            assert torch.count_nonzero(full).item() == 0
        elif mode == 'remote_tile':
            assert torch.count_nonzero(full[:tile]).item() == 0
            assert torch.count_nonzero(full[tile:]).item() > 0
        results.append({'rows': rows, 'tile_rows': tile, 'mode': mode, 'outputs_bitwise_equal': True})
    return {'scope': 'Isolated A3 native W8A8 routed expert computation. No EP communication, latency, or full-model claim.',
            'cases': results}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('receipt', type=Path)
    args = cli.parse_args()
    args.receipt.write_text(json.dumps(probe(), indent=2) + '\n')
