"""Compare production NPU RMS/RoPE before and after selecting local query rows."""

import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path

import torch
import torch_npu

from probe_prefill_wqb_local_rows import BAND, GROUPS, INPUT, ROWS, load_projection, pack, project
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE


HEAD_DIM = 512
LOCAL_HEADS = 16
ROWS_PER_PEER = ROWS // GROUPS


def config_values(config):
    text = config.get("text_config", config)
    rope_dim = int(text["qk_rope_head_dim"])
    eps = float(text["rms_norm_eps"])
    assert 0 < rope_dim <= HEAD_DIM and rope_dim % 2 == 0
    return rope_dim, eps


def phases(end, rope_dim):
    positions = torch.arange(end - ROWS, end, dtype=torch.float32)
    steps = torch.arange(0, rope_dim, 2, dtype=torch.float32)
    angles = positions[:, None] * torch.pow(10000, -steps / rope_dim)[None, :]
    return tuple(values.repeat_interleave(2, dim=-1).view(ROWS, 1, 1, rope_dim).to(torch.bfloat16).npu()
                 for values in (angles.cos(), angles.sin()))


def rms(value, ones, eps):
    return torch_npu.npu_rms_norm(value, ones, eps)[0]


def rotate(query, kv, cos, sin, nope):
    Dsv4NpuRoPE.apply_rotary_mul_inplace(query, kv, cos, sin, qk_nope_dim=nope)


def examine(inputs, keys, parts, full, ones, eps, end, rope_dim):
    cos, sin = phases(end, rope_dim)
    nope = HEAD_DIM - rope_dim
    baseline_q, baseline_kv = [], []
    for weight in parts:
        q = rms(project(inputs, weight).view(ROWS, LOCAL_HEADS, HEAD_DIM), ones, eps)
        kv = keys.clone()
        rotate(q, kv, cos, sin, nope)
        baseline_q.append(q)
        baseline_kv.append(kv)
    split_kv = keys.clone()
    rotate(split_kv, None, cos, sin, nope)
    kv_checks = [torch.equal(split_kv, ref) for ref in baseline_kv]
    checks = []
    for start in range(0, ROWS, ROWS_PER_PEER):
        rows = slice(start, start + ROWS_PER_PEER)
        q = rms(project(inputs[rows], full).view(ROWS_PER_PEER, GROUPS * LOCAL_HEADS, HEAD_DIM), ones, eps)
        rotate(q, None, cos[rows], sin[rows], nope)
        for band, expected in enumerate(baseline_q):
            got = q[:, band * LOCAL_HEADS:(band + 1) * LOCAL_HEADS]
            ref = expected[rows]
            equal = torch.equal(got, ref)
            checks.append({"bitwise_equal": equal,
                           "max_abs_error": 0.0 if equal else (got.float() - ref.float()).abs().max().item()})
    return {"prefix_end": end, "query_checks": checks, "full_kv_unchanged_by_split_call": kv_checks}


def run(root):
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
    rope_dim, eps = config_values(json.loads((root / "config.json").read_bytes()))
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    weight, scales = load_projection(root, index, 19)
    parts = [pack(weight[i:i + BAND], scales[i:i + BAND]) for i in range(0, GROUPS * BAND, BAND)]
    full = pack(weight, scales)
    rng = torch.Generator().manual_seed(78192)
    inputs = torch.randn((ROWS, INPUT), dtype=torch.bfloat16, generator=rng).npu()
    keys = torch.randn((ROWS, 1, HEAD_DIM), dtype=torch.bfloat16, generator=rng).npu()
    ones = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device="npu")
    cases = [examine(value, keys, parts, full, ones, eps, end, rope_dim)
             for end in (8192, 65536) for value in (inputs, -inputs)]
    rope_source = Path(inspect.getfile(Dsv4NpuRoPE))
    return {"scope": "Actual layer-19 W8A8 WQ_B, production NPU RMS and RoPE, deterministic synthetic values and matching position tables.",
            "rope_source_sha256": sha256(rope_source.read_bytes()).hexdigest(),
            "weight_sha256": sha256(weight.numpy().tobytes()).hexdigest(),
            "rope_dim": rope_dim, "eps": eps, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        print(json.dumps(run(args.model), indent=2, allow_nan=False))
