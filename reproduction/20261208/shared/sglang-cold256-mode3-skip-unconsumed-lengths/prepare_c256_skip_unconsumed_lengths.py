"""Skip mode-3 lengths after the selected backend has finished checking them."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


BACKEND = "c5f1f7d9c1933db385be0a74e3d68b9dbf261e948c05d411694aecdaa044075a"
COMPONENTS = "1ffacc57139fa2ac36380a427d07d04bafd0ca37f853f1896c0072b80ec5c486"
SWITCH = "SGLANG_TASK18_SKIP_UNCONSUMED_QLI_LENGTHS"
CALL = "                selected,candidates=run_a3_qli("
ORIGINAL_ARG = "lengths_output=buf.lengths[layer.layer_id],qli_op=qli_op)"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


GUARD = """
def _task18_skip_mode3_lengths(local_enabled, local_entry, source, filter_candidates, shadow_active, warm_pending):
    return (local_enabled and local_entry and not source and not filter_candidates
            and not shadow_active and not warm_pending)
"""

OBSERVE = f"""
_TASK18_SKIP_UNCONSUMED_QLI_LENGTHS = os.environ.get("{SWITCH}") == "1"
_MODE3_LENGTH_OMISSIONS = {{}}


def _task18_note_length_omission(layer_id, ratio):
    from time import time_ns
    from sglang.srt.runtime_context import get_parallel

    rank = get_parallel().tp_rank
    count = _MODE3_LENGTH_OMISSIONS.get((rank, ratio), 0) + 1
    _MODE3_LENGTH_OMISSIONS[(rank, ratio)] = count
    if count % 32 == 1:
        print(f"TASK18_MODE3_LENGTH_OMITTED rank={{rank}} layer={{layer_id}} "
              f"ratio={{ratio}} ordinal={{count}} wall_ns={{time_ns()}}", flush=True)
"""

SELECT = """                lengths = buf.lengths[layer.layer_id]
                if _TASK18_SKIP_UNCONSUMED_QLI_LENGTHS:
                    from qli_warm_validation import needs_check

                    skip_lengths = _task18_skip_mode3_lengths(
                        os.environ.get("SGLANG_QLI_LOCAL_PREPARATION") == "1",
                        callable(getattr(qli_op, "run_local_preparation", None)),
                        idx.is_candidate_source, idx.uses_candidates,
                        shadow is not None and shadow.active is not None,
                        needs_check(ratio),
                    )
                    if skip_lengths:
                        lengths = None
                        _task18_note_length_omission(layer.layer_id, ratio)
"""


def emit(backend, components):
    assert (digest(backend), digest(components)) == (BACKEND, COMPONENTS)
    text = backend.read_text()
    assert text.count("import torch\n") == 1
    text = text.replace("import torch\n", "import os\n\nimport torch\n", 1)
    assert text.count("buf.lengths[") == 2
    assert "shadow.sparse(layer.layer_id,index_source,selected,buf.lengths[index_source],sparse_args)" in text
    assert text.count(CALL) == text.count(ORIGINAL_ARG) == 1
    anchor = "def make_backend_class(bindings:A3Bindings):\n"
    assert text.count(anchor) == 1
    rendered = text.replace(anchor, GUARD + OBSERVE + "\n\n" + anchor, 1)
    rendered = rendered.replace(CALL, SELECT + CALL, 1)
    rendered = rendered.replace(ORIGINAL_ARG, "lengths_output=lengths,qli_op=qli_op)", 1)
    compile(rendered, str(backend), "exec")
    return rendered


def verify_guard():
    state = {}
    exec(compile(GUARD, "<mode3-length-demand>", "exec"), state)
    check = state["_task18_skip_mode3_lengths"]
    states = list(product((False, True), repeat=6))
    passing = [case for case in states if check(*case)]
    assert passing == [(True, True, False, False, False, False)]
    return {"boolean_cases": len(states), "only_one_mode3_case_omits_lengths": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("backend", "components", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(emit(args.backend, args.components))
    print(json.dumps({
        "scope": "One mode3-only change after warm validation. Original Sparse MLA arguments.",
        "backend_sha256": BACKEND, "source_components_sha256": COMPONENTS,
        "emitted_sha256": digest(args.output), "switch": SWITCH, **verify_guard(),
    }, indent=2))
