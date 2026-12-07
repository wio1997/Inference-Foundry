"""Stage the opt-in native Prefill path onto the measured xLLM package."""

import argparse
from hashlib import sha256
from pathlib import Path


MODEL_SOURCE = "7bcefdb751657f1cf57d5aaaaca14ae18a149c811378b90eb14a12fc3568e2f7"
ROUTE_START = "        # 1) Gate: compute logits + moe_gating_top_k_hash.\n"
ROUTE_FINISH = "        # 2) EP: zero out non-local expert weights (C++ fused_moe.cpp:843-850).\n"
FORWARD = "    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:\n"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Expected a unique runtime source anchor")
    return source.replace(before, after, 1)


def prepare(raw):
    if sha256(raw).hexdigest() != MODEL_SOURCE:
        raise ValueError("Expected the xLLM W8A8 model mounted by the verified runtime")
    original = raw.decode()
    header, moes = original.split("class DeepseekV4MoE(nn.Module):\n", 1)
    body, tail = moes.split("\n# ---------------------------------------------------------------------------\n", 1)
    header = replace_once(header, "import threading\n", "import os\nimport threading\n")
    header = replace_once(
        header, "from xllm.python.layers.moe_parallel import dp_gather_tokens\n",
        "from xllm.python.layers.moe_parallel import TokenParallelLayout, dp_gather_tokens\n",
    )
    anchor = "        self.w4a8_dynamic = False\n"
    body = replace_once(body, anchor, anchor + '''
        self._task18_fused_library = (
            os.environ.get("XLLM_TASK18_FUSED_EP_PREFILL_LIBRARY") if dtype == torch.bfloat16 else None
        )
        self._task18_fused_scales = None
        self._task18_fused_group = None
''')
    prep = "        self.shared_experts.gate_up_proj.process_weights_after_loading()\n"
    body = replace_once(body, prep, '''        if (
            self._task18_fused_library
            and self.cfg.model_type == "deepseek_v41"
            and self.moe_tp_size == 1
            and (self.cfg.tp_size, self.dp_size, self.cfg.ep_size) == (4, 4, 16)
            and self.num_total_experts == 384 and self.topk == 6
            and self.cfg.hidden_size == 5120 and self.inter_local == 2304
            and self.cfg.swiglu_limit == 10.0 and not self.hash_layer
            and not self.w4a8_dynamic and self.experts_w13.device.type == "npu"
        ):
            from xllm_fused_ep_layout import fused_scale_bits
            from xllm_fused_ep_prefill import prepare_native_binding, source_tile_rows

            prepare_native_binding(self._task18_fused_library)
            self._task18_fused_tile_rows = source_tile_rows(self.cfg.hidden_size, self.topk)
            self._task18_fused_scales = (
                fused_scale_bits(self.experts_w13_scale),
                fused_scale_bits(self.experts_w2_scale),
            )
''' + prep)
    body = replace_once(body, FORWARD, FORWARD + '''        if self._task18_fused_scales is not None:
            from xllm_fused_ep_prefill import prefill_counts, run_prefill

            selection = prefill_counts(get_forward_context().metadata, self.dp_size, in_acl_graph())
            if selection is not None:
                counts, raw = selection
                layout = TokenParallelLayout.from_dp(
                    hidden.shape[0], self.cfg.tp_size, self.cfg.tp_rank,
                    self.dp_size, self.dp_rank, counts,
                )
                if self._task18_fused_group is None:
                    group, rank, size = distributed.moe_ep_hccl_info(hidden.device)
                    if (rank, size) != (self.cfg.ep_rank, self.cfg.ep_size):
                        raise RuntimeError("Fused Prefill expert group does not match the model")
                    self._task18_fused_group = group
                return run_prefill(self, hidden, layout, counts, raw, self._task18_fused_group)

''')
    old_method = """    def _forward_gathered_experts(
        self, hidden: torch.Tensor, gate_input_ids: torch.Tensor | None,
    ) -> torch.Tensor:
"""
    if body.count(ROUTE_START) != 1 or body.count(ROUTE_FINISH) != 1:
        raise ValueError("Expected the measured MoE gate boundaries")
    gate = ROUTE_START + body.split(ROUTE_START, 1)[1].split(ROUTE_FINISH, 1)[0]
    route_method = """    def _route_expert_rows(
        self, hidden: torch.Tensor, gate_input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
"""
    body = replace_once(
        body, old_method + gate,
        route_method + gate.rstrip() + "\n        return topk_weights, topk_idx\n\n"
        + old_method + "        topk_weights, topk_idx = self._route_expert_rows(hidden, gate_input_ids)\n\n",
    )
    result = header + "class DeepseekV4MoE(nn.Module):\n" + body
    result += "\n# ---------------------------------------------------------------------------\n" + tail
    compile(result, "deepseek_v4.py", "exec")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    edited = prepare(args.source.read_bytes())
    with args.output.open("x") as stream:
        stream.write(edited)
