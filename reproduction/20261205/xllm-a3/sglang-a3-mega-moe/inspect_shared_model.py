"""Capture the actual loaded SGLang shared-expert representation once at startup."""

import json

import torch
import torch_npu


def tensor_layout(value):
    if not isinstance(value, torch.Tensor):
        return None
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "format": torch_npu.get_npu_format(value),
    }


def inspect_shared_model(model):
    import torch.distributed as dist

    layers = [
        module for module in model.modules()
        if getattr(getattr(module, "experts", None), "num_experts", None) == 400
        and getattr(module, "shared_experts", None) is not None
    ]
    if not layers:
        raise RuntimeError("Expected 1017 W8A8 shared and routed experts in the same model layer")
    # Weight tensors stay in device memory. Only layout metadata is recorded.
    layer = layers[0]
    projections = {}
    for name in ("gate_up_proj", "down_proj"):
        projection = getattr(layer.shared_experts, name)
        projections[name] = {
            key: tensor_layout(getattr(projection, key, None))
            for key in ("weight", "weight_scale", "weight_offset")
        }
    result = {
        "rank": dist.get_rank(),
        "target_layers": len(layers),
        "shared_tp1": layer._shared_expert_tp1,
        "routed_scaling_factor": layer.routed_scaling_factor,
        "scale_already_in_topk": layer.routed_scaling_factor_fused_in_topk,
        "routed_banks": {
            key: tensor_layout(getattr(layer.experts, key, None))
            for key in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        },
        "projections": projections,
    }
    print("TASK18_SHARED_MODEL_LAYOUT " + json.dumps(result), flush=True)
