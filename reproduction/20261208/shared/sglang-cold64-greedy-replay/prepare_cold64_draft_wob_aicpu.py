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
