"""Exercise the output merge in a device image without the packed MLA provider."""

import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu  # noqa: F401


def timing(fn):
    fn()
    values = []
    for _ in range(5):
        torch.npu.synchronize()
        start, stop = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        value = fn()
        stop.record()
        torch.npu.synchronize()
        values.append(start.elapsed_time(stop))
        del value
    return {"median_ms": median(values), "samples_ms": values}


def check(kernel, rows):
    heads, dim, pages, tile = 64, 512, 5, 2048
    values = torch.randn((rows, pages, heads, dim), dtype=torch.bfloat16, device="npu:0")
    has_keys = torch.rand((rows, pages), device="npu:0") > 0.35
    has_keys[0] = False
    has_keys[1] = True
    scale = torch.rand((rows, pages, heads), device="npu:0").softmax(dim=1).contiguous()
    values.masked_fill_(~has_keys[:, :, None, None], float("nan"))

    def torch_merge():
        masked = values.float().masked_fill_(~has_keys[:, :, None, None], 0)
        return (masked * scale.unsqueeze(-1)).sum(dim=1).bfloat16()

    def fused_merge():
        result = torch.empty((rows, heads, dim), dtype=values.dtype, device=values.device)
        kernel[((rows * heads * dim + tile - 1) // tile,)](
            values, scale, has_keys, result, rows, pages, heads, dim, tile,
        )
        return result

    expected = torch_merge()
    output = fused_merge()
    assert torch.count_nonzero(output[0]) == 0
    assert torch.isfinite(output).all()
    torch.testing.assert_close(expected, output, atol=0.002, rtol=0.015)
    print(json.dumps({
        "rows": rows, "heads": heads, "dim": dim, "pages": pages,
        "invalid_nan_masked": True, "empty_exact_zero": True,
        "bf16_max_abs": float((expected.float() - output.float()).abs().max().cpu()),
        "eager_merge": timing(torch_merge), "fused_merge": timing(fused_merge),
    }), flush=True)


@torch.inference_mode()
def main():
    limit = int(os.environ.get("TASK18_VISIBLE_NPU_LIMIT", "1"))
    visible = torch.npu.device_count()
    if limit not in (1, 2) or not 1 <= visible <= limit:
        raise ValueError(f"Expected one or {limit} leased logical devices, saw {visible}")
    print(json.dumps({"visible_devices": visible, "device_ordinal": 0}), flush=True)
    torch.npu.set_device(0)
    torch.npu.manual_seed(773901)
    torch.set_num_threads(1)
    path = Path(sys.argv[1]).resolve(strict=True)
    spec = importlib.util.spec_from_file_location("task18_packed_merge_portability", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._FUSED_PAGE_MERGE
    for rows in (33, 64):
        check(module._merge_packed_pages, rows)


if __name__ == "__main__":
    main()
