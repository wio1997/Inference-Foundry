"""Enable the same Engram gate reductions on the pinned Ascend runtime."""

import argparse
from hashlib import sha256
from pathlib import Path


ENGRAM = "77ec8f36c027aa02b36001ba0e976ba2075efe2d944e19492e221210ed49a8c0"
KERNEL = "9f251e3b8ebd63f0484292ddd297f3310f11217e344c3a83ee1231f3ead73688"


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Expected one Engram anchor: {original.strip()}")
    return source.replace(original, replacement, 1)


def prepare(engram, gate):
    if sha256(engram).hexdigest() != ENGRAM or sha256(gate).hexdigest() != KERNEL:
        raise ValueError("Expected scored Engram layer and pinned Triton kernel")
    gate = replace_once(gate.decode(), "    HAS_IDS: tl.constexpr,\n", """    HAS_IDS: tl.constexpr,
    NPU_SIGN: tl.constexpr = False,
""")
    gate = replace_once(gate,
        "    gate = tl.sigmoid(libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(dot), CLAMP)), dot))\n",
        """    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP))
    if NPU_SIGN:
        signed = tl.where(dot.to(tl.int32, bitcast=True) < 0, -magnitude, magnitude)
    else:
        signed = libdevice.copysign(magnitude, dot)
    gate = tl.sigmoid(signed)
""")
    gate += '''

def fused_engram_gate_npu(x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id):
    """Reuse the FP32 reduction with an Ascend-compatible sign and launch."""
    t, hc, d = x.shape
    output = torch.empty_like(x)
    if t:
        _engram_gate_kernel[(t * hc,)](
            x, kv, q_weight, k_weight, x if input_ids is None else input_ids, output,
            0 if image_token_id is None else image_token_id,
            d, hc, eps, clamp_value, triton.next_power_of_2(d), input_ids is not None,
            NPU_SIGN=True, enable_fp_fusion=False,
        )
    return output
'''
    engram = replace_once(engram.decode(),
        "from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate\n",
        """from sglang.kernels.ops.embeddings.engram_gate import (
    fused_engram_gate,
    fused_engram_gate_npu,
)
""")
    engram = replace_once(engram, "_is_hip = is_hip()\n", """_is_hip = is_hip()
_NPU_FUSED_ENGRAM_GATE = os.environ.get("SGLANG_NPU_FUSED_ENGRAM_GATE") == "1"
""")
    anchor = '    # ``kv`` is the wkv projection of the same tokens, so a shape mismatch is a\n'
    engram = replace_once(engram, anchor, '''    if (
        _NPU_FUSED_ENGRAM_GATE
        and x.device.type in ("npu", "privateuseone")
        and x.ndim == 3 and tuple(x.shape[-2:]) == (4, 5120)
        and x.dtype == kv.dtype == torch.bfloat16
        and kv.shape == (x.shape[0], 5 * 5120)
        and q_weight.shape == k_weight.shape == (4, 5120)
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() and t.device == x.device for t in (x, kv, q_weight, k_weight))
        and (input_ids is None or (
            input_ids.shape == (x.shape[0],) and input_ids.is_contiguous()
            and input_ids.device == x.device and input_ids.dtype in (torch.int32, torch.int64)
            and image_token_id is not None
        ))
    ):
        return fused_engram_gate_npu(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )
''' + anchor)
    compile(gate, "engram_gate.py", "exec")
    compile(engram, "engram.py", "exec")
    return engram, gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("engram", "gate", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    layer, kernel = prepare(args.engram.read_bytes(), args.gate.read_bytes())
    args.output.mkdir()
    for filename, source in (("engram.py", layer), ("engram_gate.py", kernel)):
        (args.output / filename).write_text(source)
