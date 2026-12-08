"""Connect the fused reduction to the UVA Engram path's original query basis."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


UVA_SHA = "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf"
KERNEL_SHA = "e95a7bab9b5bebec43c753589252802bc055d3cd81bb2af6ccd765f16ef853a9"
FLAG = "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE"


def read_source(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected production revision for {path.name}")
    return raw.decode()


def replace_once(text, original, updated):
    if text.count(original) != 1:
        raise ValueError(f"Expected one pinned source anchor: {original.splitlines()[0]}")
    return text.replace(original, updated)


def prepare_kernel(text):
    for old, new in (
        ("    X,\n    KV,\n", "    X,\n    Q,\n    KV,\n"),
        ("    NPU_SIGN: tl.constexpr = False,\n", "    NPU_SIGN: tl.constexpr = False,\n"
         "    ROTATED_QUERY: tl.constexpr = False,\n"),
        ("    key = tl.load(KV ", "    if ROTATED_QUERY:\n"
         "        query = tl.load(Q + row * D + col, mask, 0).to(tl.float32)\n"
         "    else:\n        query = x\n"
         "    key = tl.load(KV "),
        ("tl.sum(x * x, 0)", "tl.sum(query * query, 0)"),
        ("tl.sum((x * weight) * key, 0)", "tl.sum((query * weight) * key, 0)"),
        ("            x,\n            kv,\n", "            x,\n            x,\n            kv,\n"),
        (
            "def fused_engram_gate_npu(x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id):",
            "def fused_engram_gate_npu(x, kv, q_weight, k_weight, eps, clamp_value,\n"
            "                          input_ids, image_token_id, *, original_query=None):",
        ),
        ("            x, kv, q_weight, k_weight, x if input_ids is None else input_ids, output,\n",
         "            x, x if original_query is None else original_query, kv, q_weight, k_weight,\n"
         "            x if input_ids is None else input_ids, output,\n"),
        ("            NPU_SIGN=True, enable_fp_fusion=False,\n",
         "            NPU_SIGN=True, ROTATED_QUERY=original_query is not None, enable_fp_fusion=False,\n"),
    ):
        text = replace_once(text, old, new)
    return text


def prepare_dispatch(text):
    text = replace_once(text, "_GATE_CHUNK_LOGGED = False\n",
                        "_GATE_CHUNK_LOGGED = False\n"
                        f'_FUSED_ROTATED_GATE = os.environ.get("{FLAG}") == "1"\n'
                        "_FUSED_ROTATED_GATE_LOGGED = False\n")
    text = replace_once(text, "    global _GATE_CHUNK_LOGGED\n",
                        "    global _GATE_CHUNK_LOGGED, _FUSED_ROTATED_GATE_LOGGED\n")
    key_value = ("    key, value = kv.split([hc_mult * dim, dim], dim=-1)\n"
                 "    key = key.float().unflatten(-1, (hc_mult, dim))\n")
    text = replace_once(text, key_value, "")
    original = "    original = (x.float().reshape(-1, 32) @ rotation.T).reshape(x.shape)\n"
    text = replace_once(text, original, original + """    if (
        _FUSED_ROTATED_GATE
        and x.device.type in ("npu", "privateuseone")
        and x.ndim == 3 and tuple(x.shape[-2:]) == (4, 5120)
        and x.dtype == kv.dtype == torch.bfloat16
        and original.dtype == torch.float32
        and kv.shape == (x.shape[0], 5 * 5120)
        and q_weight.shape == k_weight.shape == (4, 5120)
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() and t.device == x.device for t in (x, kv, original, q_weight, k_weight))
        and (input_ids is None or (
            input_ids.shape == (x.shape[0],) and input_ids.is_contiguous()
            and input_ids.device == x.device and input_ids.dtype in (torch.int32, torch.int64)
            and image_token_id is not None
        ))
    ):
        from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate_npu

        if not _FUSED_ROTATED_GATE_LOGGED:
            print("V41_A3_FUSED_ROTATED_ENGRAM_GATE_ACTIVE", flush=True)
            _FUSED_ROTATED_GATE_LOGGED = True
        return fused_engram_gate_npu(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id,
            original_query=original,
        )
""" + key_value)
    return text


def prepare_epilogue_kernel(text):
    return text + '''


@triton.jit
def _rotated_engram_epilogue_kernel(
    X, KV, G, IDS, O, IMAGE_ID,
    D: tl.constexpr, HC: tl.constexpr, BLOCK: tl.constexpr, HAS_IDS: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HC
    col = tl.arange(0, BLOCK)
    mask = col < D
    residual = tl.load(X + row * D + col, mask, 0).to(tl.float32)
    value = tl.load(KV + token * (HC + 1) * D + HC * D + col, mask, 0).to(tl.float32)
    gate = tl.load(G + row).to(tl.float32)
    result = residual + gate * value
    if HAS_IDS:
        result = tl.where(tl.load(IDS + token) == IMAGE_ID, residual, result)
    tl.store(O + row * D + col, result, mask)


def fused_rotated_engram_epilogue_npu(x, kv, gate, input_ids, image_token_id):
    """Keep the caller's FP32 gate and fuse the residual update and mask."""
    tokens, hc, dim = x.shape
    output = torch.empty_like(x)
    if tokens:
        _rotated_engram_epilogue_kernel[(tokens * hc,)](
            x, kv, gate, x if input_ids is None else input_ids, output,
            0 if image_token_id is None else image_token_id,
            dim, hc, triton.next_power_of_2(dim), input_ids is not None,
            enable_fp_fusion=False,
        )
    return output
'''


def prepare_epilogue_dispatch(text):
    text = replace_once(text, "_GATE_CHUNK_LOGGED = False\n",
                        "_GATE_CHUNK_LOGGED = False\n"
                        f'_FUSED_ROTATED_GATE = os.environ.get("{FLAG}") == "1"\n'
                        "_FUSED_ROTATED_GATE_LOGGED = False\n")
    text = replace_once(text, "    global _GATE_CHUNK_LOGGED\n",
                        "    global _GATE_CHUNK_LOGGED, _FUSED_ROTATED_GATE_LOGGED\n")
    body = "    out = (x.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)\n"
    return replace_once(text, body, """    if (
        _FUSED_ROTATED_GATE
        and x.device.type in ("npu", "privateuseone")
        and x.ndim == 3 and tuple(x.shape[-2:]) == (4, 5120)
        and x.dtype == kv.dtype == torch.bfloat16 and gate.dtype == torch.float32
        and kv.shape == (x.shape[0], 5 * 5120) and gate.shape == x.shape[:2]
        and all(t.is_contiguous() and t.device == x.device for t in (x, kv, gate))
        and (input_ids is None or (
            input_ids.shape == (x.shape[0],) and input_ids.is_contiguous()
            and input_ids.device == x.device and input_ids.dtype in (torch.int32, torch.int64)
            and image_token_id is not None
        ))
    ):
        from sglang.kernels.ops.embeddings.engram_gate import fused_rotated_engram_epilogue_npu

        if not _FUSED_ROTATED_GATE_LOGGED:
            print("V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE", flush=True)
            _FUSED_ROTATED_GATE_LOGGED = True
        return fused_rotated_engram_epilogue_npu(x, kv, gate, input_ids, image_token_id)
""" + body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("uva", "kernel", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--epilogue-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    dispatch = prepare_epilogue_dispatch if args.epilogue_only else prepare_dispatch
    kernel = prepare_epilogue_kernel if args.epilogue_only else prepare_kernel
    paths = {
        "engram_npu_uva.py": dispatch(read_source(args.uva, UVA_SHA)),
        "engram_gate_a3.py": kernel(read_source(args.kernel, KERNEL_SHA)),
    }
    for name, source in paths.items():
        compile(source, name, "exec")
        (args.output / name).write_text(source)
    print(json.dumps({name: sha256(text.encode()).hexdigest() for name, text in paths.items()}, indent=2))
