"""Apply the proven receive bound only in the 64K sharded one-DP Prefill."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


MODEL_SHA = "446a7bde07f90ae27690c023ff83d3d1cfe897b73fb7a2d463dcbb6b9eb38c63"
WRAPPER_SHA = "30a95e29c3d88032bd683f98a5830d271b9ece171ad3d57ceb7d48e21c2c26de"
LAYOUT_SHA = "c58696ff9e2485765f0c03656f44b10c6f801fee9cda8b96c94ed7a16547dfae"
SWITCH = "SGLANG_TASK18_ONE_DP_PREFILL_BOUND"


def digest(data):
    return sha256(data).hexdigest()


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source anchor: {old[:84]!r}")
    return text.replace(old, new, 1)


BOUND = """
def one_dp_prefill_bound(counts, dp_rank, layout_rows, local_rows, tp_size, ceiling):
    # Use actual row-sharded Prefill only. The same decision requires the
    # DP-wide CPU vector, never merely the local sender's visible length.
    if (tp_size != 4 or counts is None or len(counts) != 4
            or any(type(n) is not int for n in counts)
            or sorted(counts) != [0, 0, 0, 8192]):
        return 0
    capacity = 8192 * 6
    if capacity > ceiling:
        return 0
    expected = counts[dp_rank]
    if layout_rows != expected or local_rows != expected // tp_size:
        raise ValueError("The actual HC slice is inconsistent with the single-DP receive bound")
    # Four attention-TP ranks send 2048 rows each. A destination can own
    # all six selected experts for all rows, but cannot receive more.
    return capacity
"""

SCOPE = """
_task18_front_hc_layout = ContextVar("task18_front_hc_layout", default=None)
_task18_front_bound_steps = 0


@contextmanager
def sharded_front_prefill(layout):
    token = _task18_front_hc_layout.set(layout)
    try:
        yield
    finally:
        _task18_front_hc_layout.reset(token)


def _note_one_dp_prefill_bound(layer, rows, capacity):
    global _task18_front_bound_steps
    if layer.layer_id != 0:
        return
    _task18_front_bound_steps += 1
    if _task18_front_bound_steps % 8 == 1:
        from time import time_ns

        print(f"TASK18_ONE_DP_PREFILL_BOUND rank={get_parallel().tp_rank} "
              f"layer={layer.layer_id} rows={rows} capacity={capacity} "
              f"step={_task18_front_bound_steps} wall_ns={time_ns()}", flush=True)
"""

EXACT = """        if exact:
            capacity = exact_received_capacity(ids, active, group, layer.num_experts, capacity,
                                               layer_id=layer.layer_id, global_tokens=global_tokens)
"""

BOUND_OR_EXACT = """        if exact:
            layout = _task18_front_hc_layout.get()
            bounded = 0
            if layout is not None:
                bounded = one_dp_prefill_bound(
                    global_tokens, get_parallel().attn_dp_rank, layout.rows,
                    hidden_states.shape[0], layout.size, capacity,
                )
            if bounded:
                capacity = bounded
                _note_one_dp_prefill_bound(layer, hidden_states.shape[0], capacity)
            else:
                capacity = exact_received_capacity(ids, active, group, layer.num_experts, capacity,
                                                   layer_id=layer.layer_id, global_tokens=global_tokens)
"""


def emit(model, wrapper, layout):
    assert (digest(model), digest(wrapper), digest(layout)) == (MODEL_SHA, WRAPPER_SHA, LAYOUT_SHA)
    model = replace_one(
        model.decode(), "class DeepseekV4DecoderLayerBase(nn.Module):\n",
        f'_TASK18_ONE_DP_PREFILL_BOUND = os.environ.get("{SWITCH}") == "1"\n\n\n'
        'class DeepseekV4DecoderLayerBase(nn.Module):\n',
    )
    anchor = "                            with moe_scope:\n"
    model = replace_one(
        model, anchor,
        """                            elif (
                                _TASK18_ONE_DP_PREFILL_BOUND and saved_dp is None
                                and forward_batch.is_extend_in_batch
                                and not get_is_capture_mode() and not tail_in_graph
                            ):
                                from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import sharded_front_prefill
                                moe_scope = sharded_front_prefill(hc_rows)
""" + anchor,
    )
    wrapper = replace_one(
        wrapper.decode(), "\n\nclass PrefillRouteWorkspace:\n",
        "\n\n" + BOUND + SCOPE + "\n\nclass PrefillRouteWorkspace:\n",
    )
    wrapper = replace_one(wrapper, EXACT, BOUND_OR_EXACT)
    return {"deepseek_v4.py": model, "fuseep_dsv41.py": wrapper}


def verify_bound():
    scope = {}
    exec(compile(BOUND, "<bound-fixture>", "exec"), scope)
    bound = scope["one_dp_prefill_bound"]
    safe = 0
    for active in range(4):
        counts = [8192 if d == active else 0 for d in range(4)]
        lengths = []
        for dp, rows in enumerate(counts):
            for _ in range(4):
                lengths.append(rows // 4)
                assert bound(counts, dp, rows, rows // 4, 4, 196608) == 49152
                safe += 1
        assert sum(lengths) * 6 == 49152
    fallbacks = [(None, 4, 196608), ([8192, 8192, 0, 0], 4, 196608),
                 ([8192, 1, 0, 0], 4, 196608), ([4096, 0, 0, 0], 4, 196608),
                 ([8192, 0, 0, 0], 8, 196608), ([8192, 0, 0, 0], 4, 49151)]
    for counts, size, limit in fallbacks:
        assert bound(counts, 0, 8192, 2048, size, limit) == 0
    try:
        bound([8192, 0, 0, 0], 1, 8192, 2048, 4, 196608)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected a mismatched layout to fail")
    return {"safe_rank_cases": safe, "fallback_cases": len(fallbacks), "layout_mismatch_rejected": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "wrapper", "layout", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rendered = emit(args.model.read_bytes(), args.wrapper.read_bytes(), args.layout.read_bytes())
    proof = verify_bound()
    args.output.mkdir()
    for name, source in rendered.items():
        compile(source, name, "exec")
        (args.output / name).write_text(source)
    print(json.dumps({
        "scope": "Only the front HC-sharded one-DP 8192-token Prefill skips exact capacity counting.",
        "layout_sha256": LAYOUT_SHA, "capacity": 49152,
        "output_sha256": {name: digest(source.encode()) for name, source in rendered.items()},
        **proof,
    }, indent=2))
