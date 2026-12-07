"""Check the DeepInfer online SWA/explicit-KV kernel on the xLLM CANN 9.3 runtime."""

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import torch
import torch_npu
import triton
import triton.language as tl

from probe_xllm_csa2_selected_bf16 import case, get_ops


def load_donor(root):
    original = root / "deepinfer_attention_prefill.py"
    assert hashlib.sha256(original.read_bytes()).hexdigest() == "16d67f98e5f2de5b56ee5942ac1ea8c34809760f71081f68afff32abd2d6b662"
    code = ast.parse(original.read_bytes())
    code.body = [node for node in code.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    core = next(n for n in ast.parse((root / "deepinfer_mqa_metadata.py").read_bytes()).body
                if isinstance(n, ast.FunctionDef) and n.name == "device_cube_cores")
    code.body.insert(0, core)
    module = ModuleType("candidate_deepinfer_native_prefill")
    module.__file__ = str(original)
    sys.modules[module.__name__] = module
    scope = vars(module)
    scope.update(torch=torch, triton=triton, tl=tl, lru_cache=lru_cache)
    # Triton looks up source through inspect; preserve the original function
    # positions by compiling and executing the stripped module at that path.
    exec(compile(code, str(original), "exec"), scope)
    return scope["flash_mla_sparse_fwd"]


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(5734)
    root = Path(sys.argv[1])
    dense = get_ops(str(root / "original.py"))
    donor = load_donor(root)

    def forward(q, keys, positions, first, offsets, topk, scale, sinks):
        absolute = positions[:, None] - offsets.numel() + 1 + offsets
        swa = torch.where(absolute >= 0, absolute - first, -1)
        indices = torch.cat((swa, topk), dim=-1).sort(dim=-1).values
        valid = (indices >= 0) & (indices < keys.shape[0])
        valid[:, 1:] &= indices[:, 1:] != indices[:, :-1]
        indices = torch.where(valid, indices, -1).to(torch.int32).contiguous()
        return donor(q, keys, indices, scale, attn_sink=sinks)[0]

    target = {"_SELECTED_PREFILL_QUERY_TILE": 2048, "_csa2_selected_prefill_tile": forward}
    for rows, prefix, ratio in ((512, 32768, 2), (512, 65024, 1), (512, 130560, 2), (2048, 129024, 1)):
        print(json.dumps(case(dense, target, rows, prefix, ratio)), flush=True)


if __name__ == "__main__":
    main()
