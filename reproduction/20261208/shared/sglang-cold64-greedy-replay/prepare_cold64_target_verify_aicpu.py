"""Bind only the target Verify WoB reduction to the prewarmed AI_CPU group."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


def bind_verify_model(text, *, wire_fp32=False, original_layout=False):
    cls, = (n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "MQALayer")
    lines = text.splitlines(keepends=True)
    assert wire_fp32 or not original_layout
    reduction = (
        "            if target_verify_reduce:\n"
        "                from hc_row_shard import aicpu_target_verify_all_reduce\n"
        "                o = aicpu_target_verify_all_reduce(o)\n"
        "            else:\n"
        "                o = attn_tp_all_reduce(o)\n"
    )
    if wire_fp32:
        reduction = (
            "            if target_verify_reduce and o.shape[0] in (5, 10, 15, 20):\n"
            "                from hc_row_shard import mark_fp32_target_verify\n"
            "                mark_fp32_target_verify(o.shape[0])\n"
            "                o = attn_tp_all_reduce(o.float()).to(o.dtype)\n"
            "            else:\n"
            "                o = attn_tp_all_reduce(o)\n"
        )
    prior_call = "self._project_wo_b(o, defer_all_reduce"
    prior_call += ")" if original_layout else ", return_wo_b_partial=return_wo_b_partial)"
    prior_signature = "defer_all_reduce: bool = False):" if original_layout else "*, return_wo_b_partial: bool = False):"
    new_signature = prior_signature[:-2]
    if original_layout:
        new_signature += ", *"
    new_signature += ", target_verify_reduce: bool = False):"
    edits = {
        "forward": (
            (prior_call, prior_call[:-1] + ", "
             "target_verify_reduce=forward_batch.forward_mode.is_target_verify())", 2),
        ),
        "_project_wo_b": (
            (prior_signature, new_signature, 1),
            ("            o = attn_tp_all_reduce(o)\n", reduction, 1),
        ),
    }
    for node in reversed(cls.body):
        if not isinstance(node, ast.FunctionDef) or node.name not in edits:
            continue
        start, end = node.lineno - 1, node.end_lineno
        method = "".join(lines[start:end])
        for old, new, count in edits.pop(node.name):
            assert method.count(old) == count, (node.name, old)
            method = method.replace(old, new)
        lines[start:end] = method.splitlines(keepends=True)
    assert not edits
    return "".join(lines)


def bind_scoped_graph_hc(text, *, draft_wob=False):
    anchor = "    assert _AICPU_ROW_GROUP is not None\n    logging.getLogger(__name__).warning(\n"
    assert text.count(anchor) == 1
    text = text.replace(anchor, """    assert _AICPU_ROW_GROUP is not None
    marker = torch.ones(1, dtype=torch.bfloat16, device=torch.device("npu", torch.npu.current_device()))
    dist.all_reduce(marker, group=_AICPU_ROW_GROUP)
    assert float(marker.item()) == 4.0
    logging.getLogger(__name__).warning(
""", 1)
    anchor = "@dataclass(frozen=True)\nclass RowLayout:"
    assert text.count(anchor) == 1
    function = "aicpu_draft_wob_all_reduce" if draft_wob else "aicpu_target_verify_all_reduce"
    marker = "TASK18_SCOPED_DRAFT_WOB_REDUCTION" if draft_wob else "TASK18_SCOPED_TARGET_VERIFY_REDUCTION"
    return text.replace(anchor, f"""_GRAPH_AICPU_REDUCE_LOGGED = False


def {function}(partial):
    global _GRAPH_AICPU_REDUCE_LOGGED
    assert _AICPU_ROW_GROUP is not None
    assert partial.dtype == torch.bfloat16
    if not _GRAPH_AICPU_REDUCE_LOGGED:
        from sglang.srt.runtime_context import get_parallel
        assert list(get_parallel().attn_tp_group.ranks) == dist.get_process_group_ranks(_AICPU_ROW_GROUP)
        logging.getLogger(__name__).warning(
            '{marker} rank=%s rows=%s', dist.get_rank(), partial.shape[0],
        )
        _GRAPH_AICPU_REDUCE_LOGGED = True
    dist.all_reduce(partial, group=_AICPU_ROW_GROUP)
    return partial


""" + anchor, 1)


def bind_verify_hc(text):
    return bind_scoped_graph_hc(text)


def bind_verify_fp32_hc(text, *, original_layout=False):
    anchor = "@dataclass(frozen=True)\nclass RowLayout:"
    assert text.count(anchor) == 1
    marker = """_LOGGED_FP32_VERIFY = set()


def mark_fp32_target_verify(rows):
    if rows not in _LOGGED_FP32_VERIFY:
        logging.getLogger(__name__).warning(
            'TASK18_FP32_TARGET_VERIFY_REDUCTION rank=%s rows=%s', dist.get_rank(), rows,
        )
        _LOGGED_FP32_VERIFY.add(rows)


"""
    if original_layout:
        marker = marker.replace("dist.get_rank()", "torch.distributed.get_rank()", 1)
    return text.replace(anchor, marker + anchor, 1)


def prepare(model, hc):
    proof = {}
    for path, bind in ((model, bind_verify_model), (hc, bind_verify_hc)):
        raw = path.read_bytes()
        source = bind(raw.decode()).encode()
        compile(source, path.name, "exec")
        proof[path.name] = {"before_sha256": sha256(raw).hexdigest(), "after_sha256": sha256(source).hexdigest()}
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("hc", type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.model, a.hc), indent=2))
