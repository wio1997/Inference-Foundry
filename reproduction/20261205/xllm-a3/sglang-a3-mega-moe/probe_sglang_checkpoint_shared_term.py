"""Compare the A3 fused shared expert against W8A8 matmuls using layer 0 weights."""

import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from safetensors import safe_open

from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K, route
from xllm_fused_ep_layout import fused_scale_bits


CLAMP = 10.0


def load_checkpoint_expert(model, device):
    index = json.loads((model / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    projections = []
    for name, shape in (
        ("w1", (INTERMEDIATE, HIDDEN)),
        ("w3", (INTERMEDIATE, HIDDEN)),
        ("w2", (HIDDEN, INTERMEDIATE)),
    ):
        prefix = f"layers.0.ffn.shared_experts.{name}."
        keys = [prefix + suffix for suffix in ("weight", "weight_scale", "weight_offset")]
        shard, = {index[key] for key in keys}
        with safe_open(model / shard, framework="pt", device="cpu") as bank:
            weight, scale, offset = (bank.get_tensor(key) for key in keys)
        if weight.shape != shape or weight.dtype != torch.int8:
            raise ValueError(f"Unexpected weight geometry for {name}")
        if scale.shape != (shape[0], 1) or scale.dtype != torch.float32:
            raise ValueError(f"Unexpected weight scales for {name}")
        if offset.shape != scale.shape or offset.count_nonzero().item():
            raise ValueError(f"Expected symmetric scale for {name}")
        if not (torch.isfinite(scale) & (scale > 0)).all().item():
            raise ValueError(f"Invalid W8A8 scale for {name}")
        projections.append((weight, scale.flatten()))
    (gate, gate_scale), (up, up_scale), (down, down_scale) = projections
    gate_up = torch.cat((gate, up)).T.contiguous().to(device)
    down = down.T.contiguous().to(device)
    scale_up = torch.cat((gate_scale, up_scale)).to(device)
    scale_down = down_scale.to(device)
    return (
        torch_npu.npu_format_cast(gate_up, 29),
        torch_npu.npu_format_cast(down, 29),
        scale_up,
        scale_down,
    )


def reference_shared(tokens, weights):
    w1, w2, s1, s2 = weights
    quantized, scale = torch_npu.npu_dynamic_quant(tokens)
    projected = torch_npu.npu_quant_matmul(
        quantized, w1, s1, pertoken_scale=scale, output_dtype=torch.bfloat16,
    )
    gate, up = projected.float().chunk(2, dim=-1)
    intermediate = torch.nn.functional.silu(gate.clamp(max=CLAMP)) * up.clamp(-CLAMP, CLAMP)
    quantized, scale = torch_npu.npu_dynamic_quant(intermediate.to(torch.bfloat16))
    return torch_npu.npu_quant_matmul(
        quantized, w2, s2, pertoken_scale=scale, output_dtype=torch.bfloat16,
    )


def check_checkpoint_shared(mega_moe, context, banks, model: Path, rank, world, device):
    real = load_checkpoint_expert(model, device)
    w1, w2, s1, s2 = real
    shared = {
        "shared_l1_weights": [w1],
        "shared_l2_weights": [w2],
        "shared_l1_weights_sf": [fused_scale_bits(s1)],
        "shared_l2_weights_sf": [fused_scale_bits(s2)],
        "shared_weight1_type": 258,
        "shared_weight2_type": 258,
        "shared_expert_quant_out_dtype": torch.int8,
    }
    routed_w1, routed_w2, routed_s1, routed_s2 = banks
    generator = torch.Generator().manual_seed(41017 + rank)
    for rows in (8, 20):
        ids, active_cpu = route(rank, rows, world, LOCAL_EXPERTS)
        ids = ids.to(device)
        active = active_cpu.to(device=device, dtype=torch.int8)
        tokens = torch.randn((rows, HIDDEN), generator=generator).to(device=device, dtype=torch.bfloat16)
        tokens.masked_fill_(~active.bool()[:, None], 0)
        probs = torch.arange(1, TOP_K + 1, dtype=torch.float32)
        probs = ((probs / probs.sum())[None] * active_cpu[:, None]).to(device)
        zero_probs = torch.zeros_like(probs)

        def dispatch(probabilities, shared_args):
            return mega_moe(
                tokens, ids.clone(), probabilities, routed_w1, routed_w2, context,
                l1_weights_sf=routed_s1, l2_weights_sf=routed_s2, x_active_mask=active,
                activation_clamp=CLAMP, **shared_args,
            )

        reference = reference_shared(tokens, real).float().cpu()[active_cpu]
        zero, zero_counts = dispatch(zero_probs, {})
        isolated, isolated_counts = dispatch(zero_probs, shared)
        routed, routed_counts = dispatch(probs, {})
        fused, fused_counts = dispatch(probs, shared)
        isolated = isolated.float().cpu()
        routed = routed.float().cpu()
        fused = fused.float().cpu()
        expected_norm = torch.linalg.vector_norm(reference).item()
        isolated_error = torch.linalg.vector_norm(isolated[active_cpu] - reference).item()
        fused_error = torch.linalg.vector_norm(
            fused[active_cpu] - (routed[active_cpu] + reference).to(torch.bfloat16).float()
        ).item()
        has_live_tokens = bool(active_cpu.any())
        metrics = {
            "fixture": "1017-w8a8-layer0-shared",
            "rank": rank,
            "rows": rows,
            "active_rows": int(active_cpu.sum()),
            "reference_l2": expected_norm,
            "shared_relative_l2": isolated_error / expected_norm if expected_norm else None,
            "fused_relative_l2": fused_error / expected_norm if expected_norm else None,
            "shared_padded_max_abs": isolated[~active_cpu].abs().max().item() if not active_cpu.all() else 0.0,
            "fused_padded_max_abs": fused[~active_cpu].abs().max().item() if not active_cpu.all() else 0.0,
            "zero_routed_max_abs": zero.float().abs().max().item(),
            "routed_counts_preserved": torch.equal(routed_counts, fused_counts),
            "zero_counts_preserved": torch.equal(zero_counts, isolated_counts),
        }
        print(json.dumps(metrics), flush=True)
        numerics_passed = (
            expected_norm > 0 and isolated_error <= 0.05 * expected_norm and fused_error <= 0.05 * expected_norm
            if has_live_tokens else expected_norm == isolated_error == fused_error == 0
        )
        passed = (
            numerics_passed
            and metrics["shared_padded_max_abs"] == metrics["fused_padded_max_abs"] == metrics["zero_routed_max_abs"] == 0
            and metrics["routed_counts_preserved"]
            and metrics["zero_counts_preserved"]
        )
        failed = torch.tensor([not passed], dtype=torch.int32, device=device)
        dist.all_reduce(failed)
        if failed.item():
            raise RuntimeError("MegaMoE shared expert disagrees with the W8A8 reference on at least one rank")
