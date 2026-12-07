#!/usr/bin/env python3
"""Check actual 1017 projection descriptions and the Python DSpark registration."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import torch
from torch import nn

def inspect_projection(v41, config, description, layer, prefix):
    plan = v41.CSA2LayerPlan.build(
        config.n_layers, config.compress_ratios,
        config.kv_source_layer_ids, config.index_source_layer_ids,
    )
    attention = v41.DeepseekV41Attention(
        config, layer, torch.bfloat16, torch.device("meta"),
        plan.mode(layer), v41.V41_QUANT_ASCEND, description,
    )
    assert isinstance(attention.q_a_proj, nn.Linear) and attention.q_a_proj.weight.dtype == torch.bfloat16
    assert isinstance(attention.kv_proj, nn.Linear) and attention.kv_proj.weight.dtype == torch.bfloat16
    assert isinstance(attention.q_b_proj, v41.W8A8DynamicLinear)
    assert attention.q_b_proj.weight.dtype == torch.int8
    attention.q_b_proj.process_weights_after_loading = Mock()
    if attention.indexer is not None:
        assert isinstance(attention.indexer.wq_b, v41.W8A8DynamicLinear)
        attention.indexer.process_weights_after_loading = Mock()
    attention.process_weights_after_loading()
    attention.q_b_proj.process_weights_after_loading.assert_called_once_with()
    if attention.indexer is not None:
        attention.indexer.process_weights_after_loading.assert_called_once_with()
    return {
        "checkpoint_layer": f"{prefix}.{layer}",
        "wq_a": "BF16", "wkv": "BF16", "wq_b": "I8",
        "only_quantized_projections_prepare_int8_weights": True,
        "indexer_wq_b": "I8" if attention.indexer is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    import xllm.python as runtime

    # Meta allocation checks the Python model contract without native operator
    # registration. An attempted kernel call still fails on this empty module.
    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python import registry
    from xllm.python.models import deepseek_v41 as v41
    from xllm.python.models import deepseek_v41_dspark as draft

    root = args.checkpoint
    config_bytes = (root / "config.json").read_bytes()
    description_bytes = (root / "quant_model_description.json").read_bytes()
    top = json.loads(config_bytes)
    config = {**top, **top["text_config"], "tp_size": 4, "tp_rank": 0}
    description = json.loads(description_bytes)
    target = v41.DeepseekV41Config.from_dict(config)
    draft_config = draft.DeepseekV41DSparkConfig.from_dict(config)
    with patch.object(registry.current_platform, "device_type", return_value="npu"):
        assert registry.get_model_class("deepseek_v41_dspark") is draft.DeepseekV41DSparkForCausalLM
    with patch.object(registry.current_platform, "device_type", return_value="cpu"):
        try:
            registry.get_model_class("deepseek_v41_dspark")
        except NotImplementedError:
            pass
        else:
            raise AssertionError("The draft was registered for a CPU device")
    assert draft_config.n_layers == config["num_nextn_predict_layers"] == 3
    assert draft_config.n_routed_experts == config["dspark_n_routed_experts"] == 128
    assert draft_config.n_activated_experts == config["dspark_num_experts_per_tok"] == 3
    assert draft_config.compress_ratios == [0, 0, 0]
    assert not draft_config.kv_source_layer_ids and not draft_config.engram_layer_ids
    indexer_layer = min(
        int(key.split(".")[1])
        for key in description
        if key.startswith("layers.") and key.endswith(".attn.indexer.wq_b.weight")
    )
    indexer_result = inspect_projection(v41, target, description, indexer_layer, "layers")
    assert indexer_result["indexer_wq_b"] == "I8"
    projections = [
        inspect_projection(v41, target, description, 0, "layers"),
        indexer_result,
        inspect_projection(v41, target, description, target.n_layers - 1, "layers"),
        inspect_projection(v41, draft_config, description, 0, "mtp"),
        inspect_projection(v41, draft_config, description, draft_config.n_layers - 1, "mtp"),
    ]
    assert v41._projection_quant_mode({}, "missing", v41.V41_QUANT_ASCEND) == v41.V41_QUANT_ASCEND
    try:
        v41._projection_quant_mode({"example.weight": "unhandled"}, "example", v41.V41_QUANT_ASCEND)
    except ValueError:
        invalid_tag_rejected = True
    else:
        raise AssertionError("Accepted an unsupported checkpoint projection format")
    print(json.dumps({
        "scope": "Python model registry and meta-device allocation with the actual 1017 config and projection description",
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "description_sha256": hashlib.sha256(description_bytes).hexdigest(),
        "projections": projections,
        "draft_model_type": draft_config.model_type,
        "registry_platform_selection_simulated": True,
        "draft_layers": draft_config.n_layers,
        "draft_routed_experts": draft_config.n_routed_experts,
        "draft_activated_experts": draft_config.n_activated_experts,
        "unrecognized_tags_fail": invalid_tag_rejected,
        "native_device_kernels_registered": False,
        "native_paging_or_serving_tested": False,
    }, indent=2))


if __name__ == "__main__":
    main()
