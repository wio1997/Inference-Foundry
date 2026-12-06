#!/usr/bin/env python3
"""Compare the frozen and patched Python attention factories with 1017 model dimensions."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


class TestDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = SimpleNamespace(is_csa2=False)
        self.hc = SimpleNamespace(hc_pre=lambda hidden, _mix: hidden.mean(dim=1))

    def forward(self, hidden, positions, rotary, token_ids, pre_mix, hashes, mask):
        return hidden + 1, pre_mix


class TestOutputNorm(nn.Module):
    def forward(self, value):
        return value * 2


def run_test_model(v41, model_type, layer_count, capture_layers):
    model = v41.DeepseekV41Model.__new__(v41.DeepseekV41Model)
    nn.Module.__init__(model)
    model.cfg = SimpleNamespace(model_type=model_type, hc_mult=4)
    model.embed_tokens = nn.Embedding.from_pretrained(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    model.layers = nn.ModuleList(TestDecoderLayer() for _ in range(layer_count))
    model.engram_hash = None
    model.rotary = SimpleNamespace(cos_sin_cache=None)
    model.compress_rotary = SimpleNamespace(cos_sin_cache=None)
    model.norm = TestOutputNorm()
    model.aux_hidden_capture = v41.AuxHiddenCapture(
        tuple(capture_layers), transform=lambda hidden: hidden.mean(dim=1)
    )
    context = SimpleNamespace(
        attention_backend=SimpleNamespace(reset_forward=lambda _meta: None, prepare_dsa_metadata_for_forward=lambda _meta: None),
        metadata=SimpleNamespace(),
    )
    with patch.object(v41, "get_forward_context", return_value=context):
        outputs = model(torch.tensor([0, 1]), torch.tensor([12, 13]))
    return model, outputs


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("unpatched_xllm_executor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("baseline_executor", type=Path)
    args = parser.parse_args()
    import xllm.python as runtime

    # Run the real factory and metadata builder with CPU tensors. Fail if any
    # device-only operator is called.
    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend
    from xllm.python.attention.csa_attention import DsaAttentionBackend
    from xllm.python.attention.dsa_metadata import DSA_CACHE_SLIDING_WINDOW, DSA_CACHE_TOKEN
    from xllm.python.model_executor import executor
    from xllm.python.models import deepseek_v41 as v41
    from xllm.python.models.deepseek_v41_dspark import DeepseekV41DSparkConfig, DeepseekV41DSparkForCausalLM

    baseline = load_baseline(args.baseline_executor)
    raw = args.config.read_bytes()
    parsed = json.loads(raw)
    config = {**parsed, **parsed["text_config"], "tp_size": 4, "tp_rank": 0}
    # PyCausalLM supplies the canonical model type from ModelArgs.
    config["model_type"] = "deepseek_v41"
    target = v41.DeepseekV41Config.from_dict(config)
    draft = DeepseekV41DSparkConfig.from_dict(config)
    attention = SimpleNamespace(
        sliding_window=draft.sliding_window,
        num_heads=draft.n_heads // 4,
        quant_mode=v41.V41_QUANT_ASCEND,
    )
    cpu = torch.device("cpu")
    target_config = {**config, **asdict(target)}
    draft_config = {**config, **asdict(draft)}
    with patch.object(executor.current_platform, "is_npu", return_value=True):
        old_target = baseline._create_attention_backend(attention, cpu, torch.bfloat16, target_config)
        old_draft = baseline._create_attention_backend(attention, cpu, torch.bfloat16, draft_config)
        new_target = executor._create_attention_backend(attention, cpu, torch.bfloat16, target_config)
        new_draft = executor._create_attention_backend(attention, cpu, torch.bfloat16, draft_config)
    assert type(old_draft) is DsaAttentionBackend
    assert type(old_target) is type(new_target) is type(new_draft) is Csa2AttentionBackend
    assert old_target.group_infos == new_target.group_infos
    assert [(group.cache_type, group.ratio) for group in new_target.group_infos] == [
        (DSA_CACHE_SLIDING_WINDOW, 1), (DSA_CACHE_TOKEN, 1), (DSA_CACHE_TOKEN, 2),
    ]
    assert [(group.cache_type, group.ratio) for group in new_draft.group_infos] == [(DSA_CACHE_SLIDING_WINDOW, 1)]
    assert [len(layer) for layer in new_draft.caches_info] == [1, 1, 1]
    target_tables = [
        torch.tensor([[7, 9]], dtype=torch.int32),
        torch.tensor([[11, 12]], dtype=torch.int32),
        torch.tensor([[14, 15]], dtype=torch.int32),
    ]
    query = dict(
        kv_seq_lens=[131],
        q_seq_lens=[5],
        positions=torch.arange(126, 131),
        is_prefill=False,
        is_chunked_prefill=True,
    )
    result = new_draft._builder.build(target_tables[:1], **query)
    slots = [1022, 1023, 1152, 1153, 1154]
    assert [layer[0].tolist() for layer in result.slot_mappings] == [slots] * 3
    assert [layer[0].tolist() for layer in result.block_tables] == [[[7, 9]]] * 3
    try:
        new_draft._builder.build(target_tables, **query)
    except ValueError as error:
        assert "manager count 3 exceeds group count 1" in str(error)
    else:
        raise AssertionError("Target-only block tables leaked into the draft")
    with patch.object(executor.current_platform, "is_npu", return_value=False):
        for config in (target_config, draft_config):
            try:
                executor._create_attention_backend(attention, cpu, torch.bfloat16, config)
            except NotImplementedError as error:
                assert "DeepSeek-V4.1 runs on NPU only" in str(error)
            else:
                raise AssertionError("V4.1 unexpectedly admitted on CPU")
    capture_layers = config["dspark_target_layer_ids"]
    assert capture_layers == [37, 38, 39]
    start = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    _, (target_output, aux_hidden) = run_test_model(v41, target.model_type, target.n_layers, capture_layers)
    torch.testing.assert_close(target_output, (start + target.n_layers) * 2)
    torch.testing.assert_close(aux_hidden, torch.cat([start + layer for layer in capture_layers], dim=-1))
    _, target_without_draft = run_test_model(v41, target.model_type, target.n_layers, [])
    torch.testing.assert_close(target_without_draft, target_output)
    draft_body, draft_output = run_test_model(v41, draft.model_type, draft.n_layers, [])
    torch.testing.assert_close(draft_output, start + draft.n_layers)
    draft_lm = DeepseekV41DSparkForCausalLM.__new__(DeepseekV41DSparkForCausalLM)
    nn.Module.__init__(draft_lm)
    draft_lm.model = draft_body
    draft_lm.lm_head = nn.Identity()
    torch.testing.assert_close(draft_lm.compute_logits(draft_output, None), (start + draft.n_layers) * 2)
    print(json.dumps({
        "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
        "baseline_target_backend": type(old_target).__name__,
        "baseline_draft_backend": type(old_draft).__name__,
        "patched_target_backend": type(new_target).__name__,
        "patched_draft_backend": type(new_draft).__name__,
        "target_cache_group_ratios": [group.ratio for group in new_target.group_infos],
        "draft_cache_group_ratios": [group.ratio for group in new_draft.group_infos],
        "draft_layers": len(new_draft.caches_info),
        "five_query_swa_slots": slots,
        "draft_rejects_target_only_tables": True,
        "both_v41_models_reject_non_npu_platform": True,
        "checkpoint_pre_layer_capture": capture_layers,
        "target_without_draft_keeps_original_normalized_output": True,
        "draft_logits_norm_runs_once": True,
        "residual_values_checked_with_cpu_stub_layers": True,
        "device_kernel_executed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
