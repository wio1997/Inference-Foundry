"""Bind the 1017 W8A8 shared expert to the existing target Verify MegaMoE."""

from inspect import signature
import os

import torch
import torch.distributed as dist
import torch_npu

from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import _in_target_verify_graph
from sglang.srt.hardware_backend.npu.moe.sglang_mega_moe_routed import (
    HIDDEN,
    INTERMEDIATE,
    raise_if_any_rank_failed,
)
from sglang.srt.runtime_context import get_parallel


_capture_selection_reported = False
_capture_fallback_reported = False


class SharedVerifyExpert:
    def __init__(self, routed, layer, shared_args):
        self.routed = routed
        self.shared_args = shared_args
        self.minimum_verify_rows = int(os.environ.get("SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS", "1"))
        if not 1 <= self.minimum_verify_rows <= 20:
            raise ValueError("Shared Verify minimum must be between 1 and 20 rows")
        self.routed_scale = (
            1.0 if layer.routed_scaling_factor_fused_in_topk else float(layer.routed_scaling_factor)
        )
        if not 0 < self.routed_scale < float("inf"):
            raise ValueError("Invalid 1017 routed scaling factor")

    def graph_dispatch_rows(self):
        global _capture_selection_reported, _capture_fallback_reported
        captured_rows = _in_target_verify_graph.get()
        if not captured_rows:
            return 0
        rows = self.routed.batch_dispatch_rows()
        if not 0 < rows <= 20:
            return 0
        # The EP dispatch buffer may be padded to the maximum bucket even
        # when the graph is captured for fewer verification requests.
        logical_rows = captured_rows if type(captured_rows) is int else rows
        if logical_rows < self.minimum_verify_rows:
            if not _capture_fallback_reported:
                print(f"TASK18_SHARED_VERIFY_CAPTURE_FALLBACK rank={dist.get_rank()} rows={logical_rows} dispatch={rows}", flush=True)
                _capture_fallback_reported = True
            return 0
        if not _capture_selection_reported:
            print(f"TASK18_SHARED_VERIFY_CAPTURE_SELECTED rank={dist.get_rank()} rows={logical_rows} dispatch={rows}", flush=True)
            _capture_selection_reported = True
        return rows

    def __call__(self, hidden, topk, *, dispatch_rows):
        return self.routed(
            hidden, topk, dispatch_rows=dispatch_rows,
            shared_args=self.shared_args, routed_scale=self.routed_scale,
        )


def pack_projection(projection, input_columns, output_columns, device):
    weight = projection.weight
    scale = projection.weight_scale
    offset = getattr(projection, "weight_offset", None)
    if (tuple(weight.shape) != (input_columns, output_columns)
            or weight.dtype != torch.int8 or weight.device != device
            or torch_npu.get_npu_format(weight) != 29):
        raise ValueError("Expected the model's loaded transposed FRACTAL_NZ shared INT8 weight")
    if (scale.numel() != output_columns or scale.device != device
            or scale.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        raise ValueError("Expected one floating-point shared scale per output channel")
    if offset is not None and (offset.numel() != output_columns or torch.count_nonzero(offset).item()):
        raise ValueError("Fused shared W8A8 requires symmetric checkpoint weights")
    host_scale = scale.detach().to(device="cpu", dtype=torch.float32).flatten().contiguous()
    if not (torch.isfinite(host_scale).all() and (host_scale > 0).all()):
        raise ValueError("Invalid shared expert scale")
    scale_bits = (host_scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).to(device)
    return [weight], [scale_bits]


def prepare_shared_verify_experts(model, hidden, topk):
    """Prepare device weights once and compare the fused and existing two-call paths."""
    group = get_parallel().moe_ep_group.device_group
    device = hidden.device
    adapters = []
    error = None
    try:
        for layer in model.modules():
            routed = getattr(getattr(layer, "experts", None), "task18_routed_mega_moe", None)
            if routed is None:
                continue
            shared = layer.shared_experts
            if shared is None or not layer._shared_expert_tp1 or layer.num_fused_shared_experts:
                raise ValueError("Expected one separate replicated 1017 W8A8 shared expert")
            up, scale_up = pack_projection(shared.gate_up_proj, HIDDEN, 2 * INTERMEDIATE, device)
            down, scale_down = pack_projection(shared.down_proj, INTERMEDIATE, HIDDEN, device)
            args = {
                "shared_l1_weights": up,
                "shared_l2_weights": down,
                "shared_l1_weights_sf": scale_up,
                "shared_l2_weights_sf": scale_down,
                "shared_weight1_type": 258,
                "shared_weight2_type": 258,
                "shared_expert_quant_out_dtype": torch.int8,
            }
            if not set(args).issubset(signature(routed.dispatch).parameters):
                raise ValueError("Expected the CANN 9.3 MegaMoE shared INT8 interface")
            adapters.append((layer, SharedVerifyExpert(routed, layer, args)))
        if not adapters:
            raise ValueError("No target Verify MegaMoE layers are available")
    except (AttributeError, RuntimeError, ValueError) as exc:
        error = str(exc)
    raise_if_any_rank_failed(group, device, error)

    layer, adapter = adapters[0]
    fixture_rows = 20
    hidden = hidden[:fixture_rows]
    # The startup fixture uses StandardTopKOutput; its router logits are unused here.
    topk = type(topk)(topk.topk_weights[:fixture_rows], topk.topk_ids[:fixture_rows], None)
    shared_ref = layer._forward_shared_experts(hidden)
    routed_ref = adapter.routed(hidden, topk, dispatch_rows=fixture_rows)
    reference = shared_ref.add(routed_ref, alpha=adapter.routed_scale)
    fused = adapter(hidden, topk, dispatch_rows=fixture_rows)
    reference_norm = reference.float().norm()
    relative_l2 = ((fused.float() - reference.float()).norm() / reference_norm).item()
    error = None if relative_l2 <= 0.05 else f"Shared MegaMoE startup relative L2: {relative_l2}"
    raise_if_any_rank_failed(group, device, error)
    for parent, prepared in adapters:
        parent.task18_shared_verify_expert = prepared
    print(
        f"TASK18_SHARED_MEGA_MOE_READY rank={group.rank()} layers={len(adapters)} "
        f"relative_l2={relative_l2:.6f} routed_scale={adapter.routed_scale}",
        flush=True,
    )
