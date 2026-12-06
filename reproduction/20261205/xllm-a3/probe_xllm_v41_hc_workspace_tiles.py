"""Check row-partitioned DeepSeek-V4.1 HyperConnection arithmetic."""

import argparse
import ast
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def load_model(path):
    tree = ast.parse(path.read_bytes())
    sinkhorn = next(node for node in tree.body if getattr(node, "name", "") == "_hc_split_sinkhorn")
    original = next(node for node in tree.body if getattr(node, "name", "") == "DeepseekV41HyperConnection")
    methods = {"hc_mixes", "_project_hc_mixes", "hc_pre"}
    block = ast.ClassDef(
        name="HyperConnection",
        bases=[],
        keywords=[],
        body=[node for node in original.body if getattr(node, "name", "") in methods],
        decorator_list=[],
        type_params=[],
    )
    scope = {"torch": torch, "F": F}
    source = ast.fix_missing_locations(ast.Module(body=[sinkhorn, block], type_ignores=[]))
    exec(compile(source, str(path), "exec"), scope)
    model = scope["HyperConnection"]()
    model.hc_mult = 4
    model.sinkhorn_iters = 20
    model.hc_eps = 1e-6
    model.norm_eps = 1e-6
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("tiled", type=Path)
    parser.add_argument("--npu", action="store_true")
    args = parser.parse_args()
    if args.npu:
        import torch_npu

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    device = "npu:0" if args.npu else "cpu"
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(742)
    base, candidate = load_model(args.original), load_model(args.tiled)
    report = []
    for rows, hidden, dtype, strided in (
        (5, 5120, torch.bfloat16, False),
        (512, 5120, torch.bfloat16, False),
        (513, 5120, torch.bfloat16, False),
        (1027, 5120, torch.bfloat16, True),
        (1024, 256, torch.float32, False),
    ):
        shape = (rows, hidden, 4) if strided else (rows, 4, hidden)
        x = torch.randn(shape, generator=rng).to(device=device, dtype=dtype)
        if strided:
            x = x.transpose(1, 2)
        weight = (torch.randn((24, 4 * hidden), generator=rng) / (4 * hidden) ** 0.5).to(device)
        scale = torch.tensor([0.15, 0.2, 0.1], device=device)
        bias = torch.randn(24, generator=rng).to(device)
        before, after = base.hc_mixes(x, weight, scale, bias), candidate.hc_mixes(x, weight, scale, bias)
        errors = []
        for eager, tiled in zip(before, after):
            eager, tiled = eager.cpu(), tiled.cpu()
            torch.testing.assert_close(tiled, eager, rtol=2e-5, atol=2e-6)
            errors.append((tiled - eager).abs().max().item())
        pre_before, pre_after = base.hc_pre(x, before[0]).cpu(), candidate.hc_pre(x, before[0]).cpu()
        torch.testing.assert_close(pre_after, pre_before, rtol=0, atol=0)
        report.append({
            "rows": rows,
            "hidden": hidden,
            "input_dtype": str(dtype),
            "strided": strided,
            "pre_post_comb_max_abs": errors,
            "same_mix_coefficient_pre_output_exact": True,
        })
    print(json.dumps({"device": device, "torch": torch.__version__, "cases": report}))


if __name__ == "__main__":
    main()
