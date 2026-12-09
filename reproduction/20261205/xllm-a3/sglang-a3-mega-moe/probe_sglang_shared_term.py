"""Measure the shared term separately in the pinned SGLang MegaMoE provider."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import get_symm_buffer_for_mega_moe, mega_moe
from probe_sglang_mega_moe import CLAMP, shared_weights
from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K, route, weights


VALUES = (-2.0, -1.0, 0.25, 1.0, 2.0, 8.0, 16.0)
PROVIDER_SHA256 = {
    "cann92": ("c5d01f53e6084680a804d672415aa88680617a8a89b90bc716dc0069cc44318a",
               "c660da77a66c10e0c2fbafaa0ad2f6509aaea41bb7b15fc0c2edf67127a8c944"),
    "cann93": ("13820e696876bc955c1bc09932264b06eae6fbb29c953347143040599fb05473",
               "9c58179d4b40dec0e97d87111bfc2522216fa8d6d9ad7682e62019ddf9189388"),
}


def check_term(rank, world, device, context, banks, shared, rows, shared_mode):
    ids, active_cpu = route(rank, rows, world, LOCAL_EXPERTS)
    active = active_cpu.to(device=device, dtype=torch.int8)
    ids = ids.to(device)
    probs = torch.arange(1, TOP_K + 1, dtype=torch.float32)
    probs = ((probs / probs.sum())[None] * active_cpu[:, None]).to(device)
    indices = (torch.arange(rows) + rank) % len(VALUES)
    x0 = torch.tensor(VALUES, dtype=torch.float32)[indices]
    tokens = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    tokens[:, 0].copy_(x0.to(device=device, dtype=tokens.dtype))
    w1, w2, s1, s2 = banks

    def run(probabilities, shared_args):
        return mega_moe(tokens, ids.clone(), probabilities, w1, w2, context,
                        l1_weights_sf=s1, l2_weights_sf=s2, x_active_mask=active,
                        activation_clamp=CLAMP, **shared_args)

    routed, route_counts = run(probs, {})
    fused, fused_counts = run(probs, shared)
    suppressed_route, suppressed_counts = run(torch.zeros_like(probs), {})
    shared_only, shared_counts = run(torch.zeros_like(probs), shared)
    dist.barrier()

    expected = torch.nn.functional.silu(x0.clamp(max=CLAMP)) * x0.clamp(min=-CLAMP, max=CLAMP)
    shared_values = shared_only.cpu().float()
    fused_delta = fused.cpu().float() - routed.cpu().float()
    routed_zero = suppressed_route.cpu().float()
    measured = {
        "rank": rank,
        "rows": rows,
        "shared_mode": shared_mode,
        "routed_counts_preserved": torch.equal(route_counts.cpu(), fused_counts.cpu()),
        "shared_only_counts_preserved": torch.equal(suppressed_counts.cpu(), shared_counts.cpu()),
        "zero_routed_probabilities_max_abs": float(routed_zero.abs().max()),
        "fused_delta_other_channels_max_abs": float(fused_delta[:, 1:].abs().max()),
        "shared_only_other_channels_max_abs": float(shared_values[:, 1:].abs().max()),
        "samples": [{
            "x": float(x0[i]),
            "expected_shared": float(expected[i]),
            "fused_minus_routed": float(fused_delta[i, 0]),
            "shared_only_minus_zero_routed": float(shared_values[i, 0] - routed_zero[i, 0]),
        } for i in torch.where(active_cpu)[0]],
    }
    print(json.dumps(measured), flush=True)
    assert measured["routed_counts_preserved"] and measured["shared_only_counts_preserved"], measured
    assert measured["zero_routed_probabilities_max_abs"] == 0, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, choices=[4], required=True)
    parser.add_argument("--provider", choices=PROVIDER_SHA256, default="cann92")
    parser.add_argument("--model", type=Path, help="also compare the checkpoint's layer 0 W8A8 shared expert")
    args = parser.parse_args()
    if args.model is not None and args.provider != "cann93":
        parser.error("--model requires the CANN 9.3 shared expert provider")
    provider = Path(import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe").__file__)
    binding = provider.parents[3] / "csrc/mc2/mega_moe.cpp"
    assert tuple(sha256(path.read_bytes()).hexdigest() for path in (provider, binding)) == PROVIDER_SHA256[args.provider]
    if args.model is not None:
        from importlib.metadata import version

        assert torch.__version__ == "2.13.0+cpu" and version("torch_npu") == "2.13.0"
        assert "/cann-9.2.0/" not in Path("/proc/self/maps").read_text()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    assert torch.npu.get_device_name(rank).startswith("Ascend910_93")
    dist.init_process_group("hccl")
    device = torch.device("npu", rank)
    context = None
    try:
        assert dist.get_world_size() == args.world
        torch.npu.config.allow_internal_format = True
        ready = torch.ones(1, dtype=torch.int32, device=device)
        dist.all_reduce(ready)
        assert ready.item() == args.world
        print(json.dumps({"rank": rank, "hccl_all_reduce_total": int(ready.item())}), flush=True)
        context = get_symm_buffer_for_mega_moe(
            dist.group.WORLD, args.world * LOCAL_EXPERTS, 128, TOP_K, HIDDEN, INTERMEDIATE,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        )
        with torch.inference_mode():
            up, down, s1, s2 = weights(rank, device, nz=True, local_experts=LOCAL_EXPERTS)
            banks = (list(up.unbind()), list(down.unbind()),
                     list(s1.reshape(LOCAL_EXPERTS, 2 * INTERMEDIATE).unbind()),
                     list(s2.reshape(LOCAL_EXPERTS, HIDDEN).unbind()))
            shared = shared_weights(device)
            cases = [("implicit", shared)]
            if args.provider == "cann93":
                explicit = dict(shared, shared_expert_quant_out_dtype=torch.int8,
                                shared_weight1_type=258, shared_weight2_type=258)
                cases.insert(0, ("explicit_int8", explicit))
            for rows in (5, 20):
                for mode, shared_args in cases:
                    check_term(rank, args.world, device, context, banks, shared_args, rows, mode)
            if args.model is not None:
                from probe_sglang_checkpoint_shared_term import check_checkpoint_shared

                check_checkpoint_shared(mega_moe, context, banks, args.model, rank, args.world, device)
        dist.barrier()
    finally:
        if context is not None:
            context.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
