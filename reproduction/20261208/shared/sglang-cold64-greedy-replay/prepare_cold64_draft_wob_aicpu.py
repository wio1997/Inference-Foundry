"""Bind the draft WoB reduction to the AI_CPU group while preserving target Verify."""

import ast


DRAFT_MODEL_PIN = "f3bbaa08eb2070a91b5181554c64afb36afed281af0ea703f03cc2c906ea6f58"
DRAFT_DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4_dspark.py"


def bind_draft_wob(text):
    cls, = (node for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef) and node.name == "DSparkAttention")
    method, = (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    lines = text.splitlines(keepends=True)
    start, stop = method.lineno - 1, method.end_lineno
    block = "".join(lines[start:stop])
    anchor = "        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)\n"
    assert block.count(anchor) == 1
    block = block.replace(anchor, """        assert _is_npu and not defer_all_reduce
        assert self.wo_b.reduce_results and self.attn_tp_size == 4
        from hc_row_shard import aicpu_draft_wob_all_reduce
        out, _ = self.wo_b(value, skip_all_reduce=True)
        out = aicpu_draft_wob_all_reduce(out)
""", 1)
    return "".join(lines[:start]) + block + "".join(lines[stop:])


def bind_first_stage_fp32(text):
    return bind_draft_wob_wire_fp32(text, layers=(0,))


def bind_draft_wob_wire_fp32(text, *, layers):
    assert layers in {(0,), (0, 1, 2)}
    cls, = (n for n in ast.parse(text).body
            if isinstance(n, ast.ClassDef) and n.name == "DSparkAttention")
    method, = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    lines = text.splitlines(keepends=True)
    start, stop = method.lineno - 1, method.end_lineno
    body = "".join(lines[start:stop])
    anchor = "        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)\n"
    assert body.count(anchor) == 1
    replacement = """        use_fp32_wire = (
            _is_npu
            and self.layer_id == 0
            and value.shape[0] in (4, 8, 12, 16)
            and forward_batch.forward_mode.is_target_verify()
            and not defer_all_reduce
            and self.wo_b.reduce_results
            and self.wo_b.use_dp_attention_reduce
            and self.attn_tp_size == 4
        )
        if use_fp32_wire:
            from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
            from sglang.srt.runtime_context import get_forward

            use_fp32_wire = not get_forward().sp_active and not should_skip_mlp_all_reduce()
        if use_fp32_wire:
            from sglang.srt.layers.dp_attention import attn_tp_all_reduce

            out, _ = self.wo_b(value, skip_all_reduce=True)
            out = attn_tp_all_reduce(out.float()).to(out.dtype)
            if not getattr(self, "_task18_mtp0_fp32_logged", False):
                import logging

                logging.getLogger(__name__).warning(
                    "TASK18_MTP0_FP32_REDUCTION rank=%s rows=%s",
                    torch.distributed.get_rank(), value.shape[0],
                )
                self._task18_mtp0_fp32_logged = True
        else:
            out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
"""
    if layers == (0, 1, 2):
        replacement = replacement.replace("self.layer_id == 0", "self.layer_id in (0, 1, 2)")
        replacement = replacement.replace(
            '"TASK18_MTP0_FP32_REDUCTION rank=%s rows=%s",\n'
            '                    torch.distributed.get_rank(), value.shape[0],',
            '"TASK18_DRAFT_WOB_FP32_REDUCTION rank=%s layer=%s rows=%s",\n'
            '                    torch.distributed.get_rank(), self.layer_id, value.shape[0],',
        )
    result = "".join(lines[:start]) + body.replace(anchor, replacement, 1) + "".join(lines[stop:])
    compile(result, DRAFT_DESTINATION, "exec")
    return result
