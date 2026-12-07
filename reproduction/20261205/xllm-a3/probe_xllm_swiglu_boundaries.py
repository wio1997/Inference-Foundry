"""Compare native SwiGLU across all BF16 gate bit patterns and clamp bounds."""

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch_npu


def main():
    root = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("reference", root / "probe_xllm_v41_shared_swiglu_tiles.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    reference = helper.load(root / "original.py")
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    controls = [-float("inf"), -20, -10.0625, -10, -9.9375, -1, -0.0, 0.0, 1, 9.9375, 10, 10.0625, 20, float("inf"), float("nan")]
    gates = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    left = gates.repeat(len(controls))
    right = torch.tensor(controls, dtype=torch.bfloat16).repeat_interleave(gates.numel())
    count = left.numel()
    lanes = 2304
    pad = (-count) % lanes
    x = torch.cat((torch.nn.functional.pad(left, (0, pad)).view(-1, lanes),
                   torch.nn.functional.pad(right, (0, pad)).view(-1, lanes)), dim=-1).to("npu:0")
    a = reference(x, 10.0).cpu().flatten()[:count]
    b = torch_npu.npu_clipped_swiglu(x, dim=-1, alpha=1.0, limit=10.0,
                                     bias=0.0, interleaved=False).cpu().flatten()[:count]
    finite_input = torch.isfinite(left) & torch.isfinite(right)
    same_value = (a == b) | (torch.isnan(a) & torch.isnan(b))
    finite_diff = finite_input & ~same_value
    abs_error = (a.float() - b.float()).abs()
    result = {
        "finite_pairs": int(finite_input.sum()),
        "finite_pairs_with_difference": int(finite_diff.sum()),
        "finite_max_absolute_error": float(abs_error[finite_input].max()),
        "nonfinite_pairs": int((~finite_input).sum()),
        "nonfinite_pairs_with_difference": int((~finite_input & ~same_value).sum()),
        "signed_zero_differences": int(((a == 0) & (b == 0) & (a.view(torch.int16) != b.view(torch.int16))).sum()),
    }
    print(json.dumps(result))
    assert not finite_diff.any()


if __name__ == "__main__":
    main()
