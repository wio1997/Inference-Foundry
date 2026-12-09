"""Validate CANN 9.3 model-kernel dispatch against CPU references and graph replay."""

import json

import torch
import torch_npu

from sgl_kernel_npu.implementation.torch_native.hyper_conn.mhc_post_dpskv4 import (
    mhc_post_dpskv4 as reference_mhc,
)
from sgl_kernel_npu.implementation.torch_native.rope.inplace_partial_rotary_mul import (
    inplace_partial_rotary_mul as reference_rope,
)
from sgl_kernel_npu.operators.hyper_conn.mhc_post_dpskv4 import mhc_post_dpskv4
from sgl_kernel_npu.operators.moe.moe_gating_top_k import moe_gating_top_k
from sgl_kernel_npu.operators.rope.inplace_partial_rotary_mul import inplace_partial_rotary_mul


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(1151)
    rows = 20
    x_rope = (torch.randn((rows, 1, 17, 512), generator=generator) * 0.2).bfloat16()
    angles = torch.randn((rows, 1, 1, 32), generator=generator)
    cos = angles.cos().repeat_interleave(2, dim=-1).bfloat16()
    sin = angles.sin().repeat_interleave(2, dim=-1).bfloat16()
    rope_kwargs = {"rotary_mode": "interleave", "partial_slice": [448, 512]}
    rope_cpu = reference_rope(x_rope.clone()[:, :, :16, :], cos, sin, **rope_kwargs)
    kv_rope_cpu = reference_rope(x_rope.clone()[:, :, 16:, :], cos, sin, **rope_kwargs)
    x = (torch.randn((rows, 5120), generator=generator) * 0.2).bfloat16()
    residual = (torch.randn((rows, 4, 5120), generator=generator) * 0.2).bfloat16()
    post = torch.rand((rows, 4), generator=generator)
    comb = torch.rand((rows, 4, 4), generator=generator)
    mhc_cpu = reference_mhc(x, residual, post, comb)
    args_rope = tuple(t.npu() for t in (x_rope, cos, sin))
    args_mhc = tuple(t.npu() for t in (x, residual, post, comb))
    inputs = []
    for experts, k, router_rows in ((384, 6, 5), (128, 3, 20)):
        logits = torch.linspace(-3, 4, experts).repeat(router_rows, 1)
        bias = torch.linspace(0.15, -0.15, experts)
        bias[experts // 2:experts // 2 + 3] += 2
        inputs.append((logits, k, bias))
    args_router = [(value.npu(), k, bias.npu()) for value, k, bias in inputs]

    def forward():
        q, cos_arg, sin_arg = args_rope
        q_clone = q.clone()
        rotated = inplace_partial_rotary_mul(q_clone[:, :, :16, :], cos_arg, sin_arg, **rope_kwargs)
        kv = inplace_partial_rotary_mul(q_clone[:, :, 16:, :], cos_arg, sin_arg, **rope_kwargs)
        result = mhc_post_dpskv4(*args_mhc)
        router = [moe_gating_top_k(logits, k, bias=bias, norm_type=2, routed_scaling_factor=1.5)[:2]
                  for logits, k, bias in args_router]
        return rotated, kv, result, router

    eager = forward()
    torch.npu.synchronize()
    rotated, kv, mhc, routing = eager
    assert torch.equal(rotated.cpu()[..., :448], x_rope[:, :, :16, :448])
    assert torch.equal(kv.cpu()[..., :448], x_rope[:, :, 16:, :448])
    torch.testing.assert_close(rotated.cpu().float(), rope_cpu.float(), rtol=0.015, atol=0.005)
    torch.testing.assert_close(kv.cpu().float(), kv_rope_cpu.float(), rtol=0.015, atol=0.005)
    torch.testing.assert_close(mhc.cpu().float(), mhc_cpu.float(), rtol=0.015, atol=0.005)
    max_routing_error = 0.0
    for (logits, k, bias), (weights, indices) in zip(inputs, routing, strict=True):
        scores = torch.nn.functional.softplus(logits).sqrt()
        idx = (scores + bias).topk(k).indices
        val = scores.gather(-1, idx)
        expected = val / val.sum(dim=-1, keepdim=True) * 1.5
        order = indices.cpu().argsort(dim=-1)
        reference_order = idx.argsort(dim=-1)
        assert torch.equal(indices.cpu().gather(-1, order).long(), idx.gather(-1, reference_order))
        got = weights.cpu().gather(-1, order)
        expected = expected.gather(-1, reference_order)
        torch.testing.assert_close(got, expected, rtol=0.004, atol=0.0005)
        max_routing_error = max(max_routing_error, float((got - expected).abs().max()))

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        replay = forward()
    graph.replay()
    torch.npu.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(replay[:3], eager[:3], strict=True))
    for actual, expected in zip(replay[3], routing, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    print(json.dumps({
        "device": torch.npu.get_device_name(0),
        "rope_max_absolute_error": float((rotated.cpu().float() - rope_cpu.float()).abs().max()),
        "kv_rope_max_absolute_error": float((kv.cpu().float() - kv_rope_cpu.float()).abs().max()),
        "mhc_max_absolute_error": float((mhc.cpu().float() - mhc_cpu.float()).abs().max()),
        "routing_max_absolute_error": max_routing_error,
        "routing_geometries": [[384, 6], [128, 3]],
        "routing_rows": [5, 20],
        "bias_used_only_for_selection": True,
        "graph_replay_matches_eager": True,
    }), flush=True)


if __name__ == "__main__":
    main()
