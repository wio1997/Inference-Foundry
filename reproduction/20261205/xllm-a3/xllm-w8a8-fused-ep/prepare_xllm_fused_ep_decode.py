"""Add graph-local live-row storage and the opt-in GPU-routed Decode branch."""

import argparse
from hashlib import sha256
from pathlib import Path

from prepare_xllm_fused_ep_prefill import prepare as prepare_prefill
from prepare_xllm_fused_ep_prefill import replace_once


STATIC_SOURCE = "da416f98b8e7779e285316927058ab48d5f3166fc1e3b04428bfe52e9c408a47"
DECODE_SOURCE = "115e07321a22edfb8ac2e25d1e23bf20b447f3097f8c1c2cde33bf146e187028"
PREFILL_LAUNCHER = "aa772e045773fffd2ee36f7a346e35d48874d55dd3a94cd65c16210a151d245b"


def check_source(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Expected the verified DSA ACLGraph runtime source")
    return raw.decode()


def prepare_static(raw):
    source = check_source(raw, STATIC_SOURCE)
    anchor = "    mega_moe_token_mask: torch.Tensor | None = None\n"
    return replace_once(source, anchor, anchor + "    dsa_fused_ep_live_mask: torch.Tensor | None = None\n")


def prepare_decode(raw):
    source = check_source(raw, DECODE_SOURCE)
    anchor = "from __future__ import annotations\n"
    source = replace_once(source, anchor, anchor + "\nimport os\n")
    anchor = "        self._enable_mega_moe_token_mask = enable_mega_moe_token_mask\n"
    source = replace_once(source, anchor, anchor + '''
        self._enable_dsa_fused_ep = (
            os.environ.get("XLLM_TASK18_FUSED_EP_DECODE") == "1"
            and bool(os.environ.get("XLLM_TASK18_FUSED_EP_PREFILL_LIBRARY"))
        )
''')
    anchor = "            static.dsa_graph_token_capacity = kv_bound\n"
    source = replace_once(source, anchor, anchor + '''
            if self._enable_dsa_fused_ep:
                static.dsa_fused_ep_live_mask = torch.empty(padded_batch_size, dtype=torch.bool, device=device)
''')
    anchor = '            raise RuntimeError("DSA graph requires valid KV lengths for the live requests")\n'
    source = replace_once(source, anchor, anchor + '''
        live_mask = static.dsa_fused_ep_live_mask
        if live_mask is not None:
            if not 0 <= tokens <= live_mask.numel() or tokens % width:
                raise RuntimeError("Live DSA tokens must fit the fused EP graph bucket")
            live_mask[:tokens].fill_(True)
            live_mask[tokens:].zero_()
''')
    return source


def prepare_model(raw):
    source = prepare_prefill(raw)
    anchor = "            selection = prefill_counts(get_forward_context().metadata, self.dp_size, in_acl_graph())\n"
    source = replace_once(source, anchor, '''            metadata = get_forward_context().metadata
            live = getattr(metadata, "dsa_fused_ep_live_mask", None)
            if live is not None:
                from xllm_fused_ep_decode import run_decode

                layout = TokenParallelLayout.from_dp(
                    hidden.shape[0], self.cfg.tp_size, self.cfg.tp_rank,
                    self.dp_size, self.dp_rank, metadata.dp_execution_token_counts,
                )
                if layout.dispatch_tokens <= self._task18_fused_tile_rows:
                    return run_decode(
                        self, hidden, layout, live, self._get_task18_expert_group(), capturing=in_acl_graph(),
                    )
            selection = prefill_counts(metadata, self.dp_size, in_acl_graph())
''')
    source = replace_once(source, '''                if self._task18_fused_group is None:
                    group, rank, size = distributed.moe_ep_hccl_info(hidden.device)
                    if (rank, size) != (self.cfg.ep_rank, self.cfg.ep_size):
                        raise RuntimeError("Fused Prefill expert group does not match the model")
                    self._task18_fused_group = group
                return run_prefill(self, hidden, layout, counts, raw, self._task18_fused_group)
''', '''                return run_prefill(self, hidden, layout, counts, raw, self._get_task18_expert_group())
''')
    anchor = "    def _forward_dp_windows(\n"
    return replace_once(source, anchor, '''    def _get_task18_expert_group(self):
        if self._task18_fused_group is None:
            group, rank, size = distributed.moe_ep_hccl_info(self.experts_w13.device)
            if (rank, size) != (self.cfg.ep_rank, self.cfg.ep_size):
                raise RuntimeError("Fused expert group does not match the model")
            self._task18_fused_group = group
        return self._task18_fused_group

''' + anchor)


def prepare_launcher(raw):
    source = check_source(raw, PREFILL_LAUNCHER)
    anchor = '        -e "PYTHONPATH=/task18-moe"\n'
    overlay = '''        -e XLLM_TASK18_FUSED_EP_DECODE=1
        -v "$driver/model-prefill/acl_graph.py:$package/xllm/python/model_executor/runners/acl_graph.py:ro"
        -v "$driver/model-prefill/decode_acl_graph.py:$package/xllm/python/model_executor/runners/decode_acl_graph.py:ro"
'''
    return replace_once(source, anchor, anchor + overlay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("static", "decode", "model", "launcher"))
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    operation = {"static": prepare_static, "decode": prepare_decode, "model": prepare_model,
                 "launcher": prepare_launcher}[args.mode]
    changed = operation(args.source.read_bytes())
    if args.mode != "launcher":
        compile(changed, args.source.name, "exec")
    with args.target.open("x") as stream:
        stream.write(changed)
