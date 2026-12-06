"""Measure the same grouped W8A8 operator with 4096- and 2048-row tiles."""

import json

import torch
import torch_npu


def stats(fn):
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    output = fn()
    end.record()
    torch.npu.synchronize()
    return output, {"ms": start.elapsed_time(end), "peak_extra_bytes": torch.npu.max_memory_allocated()-before}


@torch.inference_mode()
def main():
    from xllm import xllm_export  # Native registry initialization.
    from xllm.python import initialize_runtime

    initialize_runtime()
    from xllm.python.kernels_npu.moe import grouped_moe_with_selected_experts

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(2048)
    device = "npu:0"
    hidden_size, intermediate_size, local_count, total_count, topk = 5120, 2304, 6, 16, 6
    rows = 4097

    w13 = torch.randint(-16, 16, (local_count, hidden_size, 2*intermediate_size), dtype=torch.int8, device=device)
    w2 = torch.randint(-16, 16, (local_count, intermediate_size, hidden_size), dtype=torch.int8, device=device)
    s1 = torch.full((local_count, 2*intermediate_size), 0.01, dtype=torch.float32, device=device)
    s2 = torch.full((local_count, hidden_size), 0.01, dtype=torch.bfloat16, device=device)
    x = torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=device).mul_(0.125)
    weights = torch.softmax(torch.randn((rows, topk), device=device), dim=-1).to(torch.bfloat16)

    def forward(ids, size):
        return torch.cat([
            grouped_moe_with_selected_experts(x[start:start+size], weights[start:start+size], ids[start:start+size],
              w13, w2, s1, s2, None, None, total_count, 0, local_count, 10.0)
            for start in range(0, rows, size)
        ])

    entries = []
    for skewed in (False, True):
        ids = ((torch.arange(rows, device=device)[:, None] + torch.arange(topk, device=device)[None, :]) % total_count).int()
        if skewed:
            ids[:3200] = torch.arange(topk, device=device).int()
        for tile in (4096, 2048):
            forward(ids, tile)
            torch.npu.synchronize()
        a, ma = stats(lambda: forward(ids, 4096))
        b, mb = stats(lambda: forward(ids, 2048))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        entries.append({"rows":rows,"concentrated_local_routes":skewed,"equal":True,"base_4096":ma,"candidate_2048":mb})
        del a, b
    print(json.dumps({"native_grouped_w8a8":True,"local_experts":local_count,"rows":rows,"measurements":entries}))


if __name__ == "__main__":
    main()
