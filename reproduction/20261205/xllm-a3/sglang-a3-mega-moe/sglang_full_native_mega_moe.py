"""Own the native CANN 9.3 routed contexts for the 1017 target and DSpark draft."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.npu.moe.sglang_mega_moe_routed import (
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    MAX_ROWS,
    WORLD,
    RoutedExperts,
    expert_views,
    raise_if_any_rank_failed,
)
from sglang.srt.runtime_context import get_parallel


class FullNativeRoutedExperts(RoutedExperts):
    @staticmethod
    def batch_dispatch_rows():
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        # Use the existing DP-global upper bound. The FuseEP entry rejects any
        # local sender above MAX_ROWS before it reaches this adapter.
        global_tokens = get_dp_global_num_tokens()
        if not global_tokens:
            raise ValueError("An EP collective requires common DP dispatch metadata")
        return min(MAX_ROWS, max(1, max(global_tokens)))


def prepare_full_native_experts(model, *, is_draft):
    """Bind all model-owned routing layers before initializing attention metadata."""
    provider = import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
    if sha256(Path(provider.__file__).read_bytes()).hexdigest() != (
        "13820e696876bc955c1bc09932264b06eae6fbb29c953347143040599fb05473"
    ):
        raise ValueError("Expected the CM count and dispatch ABI from CANN 9.3 P256")
    group = get_parallel().moe_ep_group.device_group
    if group.size() != WORLD:
        raise ValueError(f"Expected EP{WORLD}")
    device = torch.device("npu", torch.npu.current_device())
    layers = [module for module in model.modules() if getattr(module, "_use_ascend_fuseep", False)]
    expected = (128, 3) if is_draft else (EXPERTS, 6)
    local_error = None
    try:
        if not layers or any((layer.num_experts, layer.top_k) != expected for layer in layers):
            raise ValueError(f"Unexpected {'draft' if is_draft else 'target'} expert geometry")
        banks = [expert_views(layer) for layer in layers]
    except (AttributeError, RuntimeError, ValueError) as exc:
        local_error = str(exc)
    raise_if_any_rank_failed(group, device, local_error)

    ready = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(ready, group=group)
    if ready.item() != WORLD:
        raise RuntimeError("The model expert group did not initialize")
    experts, top_k = expected
    # Checkpoints and graph rows are shared across the whole EP group.
    context = provider.get_symm_buffer_for_mega_moe(
        group, experts, MAX_ROWS, top_k, HIDDEN, INTERMEDIATE,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
    )
    for layer, views in zip(layers, banks, strict=True):
        adapter = FullNativeRoutedExperts(provider.mega_moe, context, views, top_k=top_k)
        layer.task18_full_native_mega_moe = adapter
        # The optional Verify fusion reads only target-layer adapters.
        if not is_draft:
            layer.task18_routed_mega_moe = adapter
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    rows = 20
    layer = layers[0]
    hidden = torch.ones((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    logical_experts = experts if is_draft else 384
    ids = ((torch.arange(rows * top_k, device=device).reshape(rows, top_k) * 17) % logical_experts).long()
    if not is_draft:
        from sglang.srt.eplb.expert_location_dispatch import (
            ExpertLocationDispatchInfo,
            topk_ids_logical_to_physical,
        )

        ids = topk_ids_logical_to_physical(ids, ExpertLocationDispatchInfo.init_new(int(layer.layer_id)))
    probs = torch.full((rows, top_k), 1 / top_k, dtype=torch.float32, device=device)
    topk = StandardTopKOutput(probs, ids, None)
    with torch.inference_mode():
        output = layer.task18_full_native_mega_moe(hidden, topk, dispatch_rows=rows)
        ok = output.shape == hidden.shape and torch.isfinite(output).all().item() and output.any().item()
    raise_if_any_rank_failed(group, device, None if ok else "Native MegaMoE model startup witness failed")
    print(
        f"TASK18_CANN93_NATIVE_ROUTED_READY rank={group.rank()} draft={is_draft} "
        f"layers={len(layers)} experts={experts} top_k={top_k}",
        flush=True,
    )
    return hidden, topk
