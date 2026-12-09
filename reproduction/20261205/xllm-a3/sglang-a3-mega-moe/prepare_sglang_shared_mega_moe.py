"""Attach the optional W8A8 shared expert to the pinned SGLang Verify graph."""

import argparse
from hashlib import sha256
from pathlib import Path


ROUTED_SHA256 = "42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"
MODEL_SHA256 = "314e533c1606278d8294334edf13a23f082f1687a06f5e9bdf92a4958775ea83"


def pinned(source, expected):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected source: {source.name}")
    return raw.decode()


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Expected one patch anchor: {old.strip()}")
    return code.replace(old, new, 1)


def prepare(routed_source, model_source, output):
    routed = pinned(routed_source, ROUTED_SHA256)
    routed = replace_once(
        routed,
        """    if (layer.num_experts, layer.top_k) != (EXPERTS, TOP_K):
        raise ValueError("Expected the target's 400 physical experts and top-6 routing")
    if up.shape != (LOCAL_EXPERTS, HIDDEN, 2 * INTERMEDIATE) or down.shape != (
        LOCAL_EXPERTS, INTERMEDIATE, HIDDEN,
""",
        """    if (layer.num_experts, layer.top_k) not in ((EXPERTS, TOP_K), (128, 3)):
        raise ValueError("Expected the 1017 target or DSpark draft routing geometry")
    local_experts = layer.num_experts // WORLD
    if up.shape != (local_experts, HIDDEN, 2 * INTERMEDIATE) or down.shape != (
        local_experts, INTERMEDIATE, HIDDEN,
""",
    )
    for original in (
        "scale.numel() != LOCAL_EXPERTS * columns",
        "scale_up.view(LOCAL_EXPERTS, 2 * INTERMEDIATE)",
        "scale_down.view(LOCAL_EXPERTS, HIDDEN)",
    ):
        routed = replace_once(routed, original, original.replace("LOCAL_EXPERTS", "local_experts"))
    routed = replace_once(
        routed,
        "    def __init__(self, dispatch, context, banks):\n",
        "    def __init__(self, dispatch, context, banks, *, top_k=TOP_K):\n        self.top_k = top_k\n",
    )
    for original in ("ids.new_zeros((dispatch_rows, TOP_K))", "probs.new_zeros((dispatch_rows, TOP_K))"):
        routed = replace_once(routed, original, original.replace("TOP_K", "self.top_k"))
    routed = replace_once(
        routed,
        "    def __call__(self, hidden, topk, *, dispatch_rows=None):",
        "    def __call__(self, hidden, topk, *, dispatch_rows=None, shared_args=None, routed_scale=1.0):",
    )
    routed = replace_once(
        routed,
        "        probs = topk.topk_weights.to(torch.float32)\n",
        """        probs = topk.topk_weights.to(torch.float32)
        if routed_scale != 1.0:
            probs = probs * routed_scale
""",
    )
    routed = replace_once(
        routed,
        "            x_active_mask=active.to(torch.int8), activation_clamp=CLAMP,\n",
        "            x_active_mask=active.to(torch.int8), activation_clamp=CLAMP,\n"
        "            **({} if shared_args is None else shared_args),\n",
    )
    model = pinned(model_source, MODEL_SHA256)
    before, anchor, after = model.partition("    def forward_deepep(\n")
    if not anchor:
        raise ValueError("Missing DeepSeek MoE A2A entry point")
    after = replace_once(
        after,
        "        if hidden_states.shape[0] > 0:\n            # router_logits:",
        """        shared_verify = getattr(self, "task18_shared_verify_expert", None)
        shared_rows = shared_verify.graph_dispatch_rows() if shared_verify is not None and not sbo_enabled_flag else 0
        if hidden_states.shape[0] > 0:
            # router_logits:""",
    )
    after = replace_once(
        after,
        "            if not sbo_enabled_flag and self.num_fused_shared_experts == 0:\n",
        "            if not shared_rows and not sbo_enabled_flag and self.num_fused_shared_experts == 0:\n",
    )
    after = replace_once(
        after,
        "        if sbo_overlap_dispatch_flag:\n",
        """        if shared_rows:
            return shared_verify(hidden_states, topk_output, dispatch_rows=shared_rows)

        if sbo_overlap_dispatch_flag:
""",
    )
    output.mkdir(exist_ok=False)
    for name, code in (
        ("sglang_mega_moe_routed.py", routed),
        ("deepseek_v2.py", before + anchor + after),
    ):
        compile(code, name, "exec")
        (output / name).write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routed_source", "model_source", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.routed_source, args.model_source, args.output)
