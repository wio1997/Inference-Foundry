"""Bind the native A3 W8A8 router at SGLang's unscaled FuseEP boundary."""

import torch
import torch.distributed as dist
import torch_npu

from sglang.srt.runtime_context import get_parallel


WORLD = 16
EXPERTS = 400
LOCAL_EXPERTS = EXPERTS // WORLD
HIDDEN = 5120
INTERMEDIATE = 2304
TOP_K = 6
MAX_ROWS = 2048
CLAMP = 10.0


def expert_views(layer):
    """Use the loaded NZ banks and packed scales as per-expert tensor views."""
    up, down = layer.w13_weight, layer.w2_weight
    scale_up, scale_down = layer.w13_weight_scale, layer.w2_weight_scale
    if (layer.num_experts, layer.top_k) != (EXPERTS, TOP_K):
        raise ValueError("Expected the target's 400 physical experts and top-6 routing")
    if up.shape != (LOCAL_EXPERTS, HIDDEN, 2 * INTERMEDIATE) or down.shape != (
        LOCAL_EXPERTS, INTERMEDIATE, HIDDEN,
    ):
        raise ValueError("Unexpected W8A8 expert bank geometry")
    if up.device != down.device or up.dtype != torch.int8 or down.dtype != torch.int8:
        raise ValueError("The expert banks must carry colocated INT8 weights")
    if torch_npu.get_npu_format(up) != 29 or torch_npu.get_npu_format(down) != 29:
        raise ValueError("Expected the checkpoint loader's FRACTAL_NZ banks")
    for scale, columns in ((scale_up, 2 * INTERMEDIATE), (scale_down, HIDDEN)):
        if (scale.device != up.device or scale.dtype != torch.int64
                or scale.numel() != LOCAL_EXPERTS * columns or not scale.is_contiguous()):
            raise ValueError("Unexpected packed per-channel scale storage")
    return (
        list(up.unbind(0)),
        list(down.unbind(0)),
        list(scale_up.view(LOCAL_EXPERTS, 2 * INTERMEDIATE).unbind(0)),
        list(scale_down.view(LOCAL_EXPERTS, HIDDEN).unbind(0)),
    )


class RoutedExperts:
    def __init__(self, dispatch, context, banks):
        self.dispatch = dispatch
        self.context = context
        self.banks = banks

    @staticmethod
    def supported_batch():
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        global_tokens = get_dp_global_num_tokens()
        # Every EP rank must choose the same collective, including an idle DP group.
        return global_tokens is not None and max(global_tokens) <= MAX_ROWS

    def __call__(self, hidden, topk):
        if hidden.ndim != 2 or hidden.shape[1] != HIDDEN or hidden.dtype != torch.bfloat16:
            raise ValueError("Unexpected MegaMoE input activation geometry")
        ids = topk.topk_ids.to(torch.int32)
        probs = topk.topk_weights.to(torch.float32)
        rows = hidden.shape[0]
        if rows == 0:
            # The native operator still receives peers' routed tokens on this rank.
            hidden = hidden.new_zeros((1, HIDDEN))
            ids = ids.new_zeros((1, TOP_K))
            probs = probs.new_zeros((1, TOP_K))
        active = probs.ne(0).any(dim=-1)
        ids = torch.where(active[:, None], ids, 0)
        up, down, scale_up, scale_down = self.banks
        output, _ = self.dispatch(
            hidden, ids, probs, up, down, self.context,
            l1_weights_sf=scale_up, l2_weights_sf=scale_down,
            x_active_mask=active.to(torch.int8), activation_clamp=CLAMP,
        )
        if rows == 0:
            return output[:0]
        return output.masked_fill(~active[:, None], 0)


def raise_if_any_rank_failed(group, device, error):
    failed = torch.tensor([error is not None], dtype=torch.int32, device=device)
    dist.all_reduce(failed, group=group)
    if failed.item():
        raise RuntimeError(error or "An EP peer rejected the routed MegaMoE startup check")


def prepare_routed_experts(layers, hidden, topk, reference):
    """Prepare once after weights load and validate the actual routed output."""
    from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import get_symm_buffer_for_mega_moe, mega_moe

    group = get_parallel().moe_ep_group.device_group
    if group.size() != WORLD:
        raise ValueError(f"Expected EP{WORLD}, found EP{group.size()}")
    device = hidden.device
    # Make the HCCL handle available to the provider before creating its context.
    ready = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(ready, group=group)
    if ready.item() != WORLD:
        raise RuntimeError("Unexpected EP collective confirmation")

    error = None
    try:
        banks = [expert_views(layer) for layer in layers]
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    raise_if_any_rank_failed(group, device, error)

    context = get_symm_buffer_for_mega_moe(
        group, EXPERTS, MAX_ROWS, TOP_K, HIDDEN, INTERMEDIATE,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
    )
    adapters = [RoutedExperts(mega_moe, context, views) for views in banks]
    actual = adapters[0](hidden, topk)
    error = None
    try:
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0.045, atol=0.04)
    except AssertionError as exc:
        error = str(exc)
    try:
        raise_if_any_rank_failed(group, device, error)
    except RuntimeError:
        context.destroy()
        raise
    for layer, adapter in zip(layers, adapters, strict=True):
        layer.task18_routed_mega_moe = adapter
    max_abs = (actual.float() - reference.float()).abs().amax().item()
    print(f"TASK18_SGLANG_MEGA_MOE_READY rank={group.rank()} layers={len(layers)} max_abs={max_abs}", flush=True)
