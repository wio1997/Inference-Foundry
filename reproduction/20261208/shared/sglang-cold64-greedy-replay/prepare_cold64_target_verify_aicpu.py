"""Bind only the target Verify WoB reduction to the prewarmed AI_CPU group."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


def bind_verify_model(text):
    cls, = (n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "MQALayer")
    lines = text.splitlines(keepends=True)
    edits = {
        "forward": (
            ("self._project_wo_b(o, defer_all_reduce, return_wo_b_partial=return_wo_b_partial)",
             "self._project_wo_b(o, defer_all_reduce, return_wo_b_partial=return_wo_b_partial, "
             "target_verify_reduce=forward_batch.forward_mode.is_target_verify())", 2),
        ),
        "_project_wo_b": (
            ("*, return_wo_b_partial: bool = False):",
             "*, return_wo_b_partial: bool = False, target_verify_reduce: bool = False):", 1),
            ("            o = attn_tp_all_reduce(o)\n",
             "            if target_verify_reduce:\n"
             "                from hc_row_shard import aicpu_target_verify_all_reduce\n"
             "                o = aicpu_target_verify_all_reduce(o)\n"
             "            else:\n"
             "                o = attn_tp_all_reduce(o)\n", 1),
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


def bind_verify_hc(text):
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
    return text.replace(anchor, """_TARGET_VERIFY_REDUCE_LOGGED = False


def aicpu_target_verify_all_reduce(partial):
    global _TARGET_VERIFY_REDUCE_LOGGED
    assert _AICPU_ROW_GROUP is not None
    assert partial.dtype == torch.bfloat16
    if not _TARGET_VERIFY_REDUCE_LOGGED:
        logging.getLogger(__name__).warning(
            'TASK18_SCOPED_TARGET_VERIFY_REDUCTION rank=%s rows=%s', dist.get_rank(), partial.shape[0],
        )
        _TARGET_VERIFY_REDUCE_LOGGED = True
    dist.all_reduce(partial, group=_AICPU_ROW_GROUP)
    return partial


""" + anchor, 1)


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
