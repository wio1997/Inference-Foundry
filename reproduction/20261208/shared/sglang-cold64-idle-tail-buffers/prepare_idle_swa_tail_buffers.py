"""Reuse immutable zero-sender inputs only in the eager 32-row SWA tail."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ROUTED = "42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"
WRAPPER = "30a95e29c3d88032bd683f98a5830d271b9ece171ad3d57ceb7d48e21c2c26de"
CANN_PY = "c5d01f53e6084680a804d672415aa88680617a8a89b90bc716dc0069cc44318a"
CANN_CPP = "c660da77a66c10e0c2fbafaa0ad2f6509aaea41bb7b15fc0c2edf67127a8c944"
MOUNTED = {"sglang_mega_moe_routed.py": ROUTED, "fuseep_dsv41.py": WRAPPER}


def digest(data):
    return sha256(data).hexdigest()


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old[:88]!r}")
    return source.replace(old, new, 1)


EMPTY_HELPER = """def make_idle_tail_inputs(hidden):
    rows = 32
    device = hidden.device
    return (
        hidden.new_zeros((rows, HIDDEN)),
        torch.zeros((rows, TOP_K), dtype=torch.int32, device=device),
        torch.zeros((rows, TOP_K), dtype=torch.float32, device=device),
        torch.zeros((rows,), dtype=torch.int8, device=device),
    )


"""
EXISTING_NATIVE = """        up, down, scale_up, scale_down = self.banks
        output, _ = self.dispatch(
            hidden, ids, probs, up, down, self.context,
            l1_weights_sf=scale_up, l2_weights_sf=scale_down,
            x_active_mask=active.to(torch.int8), activation_clamp=CLAMP,
        )
        return output[:rows].masked_fill(~active[:rows, None], 0)
"""
NATIVE_WITH_IDLE = """        output = self._dispatch_native(hidden, ids, probs, active.to(torch.int8))
        return output[:rows].masked_fill(~active[:rows, None], 0)

    def _dispatch_native(self, hidden, ids, probs, active_mask):
        up, down, scale_up, scale_down = self.banks
        output, _ = self.dispatch(
            hidden, ids, probs, up, down, self.context,
            l1_weights_sf=scale_up, l2_weights_sf=scale_down,
            x_active_mask=active_mask, activation_clamp=CLAMP,
        )
        return output

    def forward_idle_replay_tail(self, hidden):
        if hidden.shape != (0, HIDDEN) or hidden.dtype != torch.bfloat16:
            raise ValueError("Expected an idle SWA tail sender")
        # Enter the same collective with the same contiguous input shapes.
        # The local rank can still process tokens routed by active peers.
        self._dispatch_native(*self.idle_tail_inputs)
        return hidden.new_empty((0, HIDDEN))
"""


def emit(routed, wrapper):
    assert (digest(routed), digest(wrapper)) == (ROUTED, WRAPPER)
    routed = replace_one(routed.decode(), "class RoutedExperts:\n", EMPTY_HELPER + "class RoutedExperts:\n")
    routed = replace_one(
        routed, "    def __init__(self, dispatch, context, banks):\n",
        "    def __init__(self, dispatch, context, banks, idle_tail_inputs):\n",
    )
    routed = replace_one(
        routed, "        self.banks = banks\n",
        "        self.banks = banks\n        self.idle_tail_inputs = idle_tail_inputs\n",
    )
    routed = replace_one(routed, EXISTING_NATIVE, NATIVE_WITH_IDLE)
    routed = replace_one(
        routed, "    adapters = [RoutedExperts(mega_moe, context, views) for views in banks]\n",
        "    idle_tail_inputs = make_idle_tail_inputs(hidden)\n"
        "    adapters = [RoutedExperts(mega_moe, context, views, idle_tail_inputs) for views in banks]\n",
    )
    wrapper = replace_one(
        wrapper.decode(), "def _note_replay_tail_moe(layer, rows, local_rows):\n",
        "def _note_replay_tail_moe(layer, rows, local_rows, reused_idle):\n",
    )
    wrapper = replace_one(
        wrapper, '              f"step={_replay_tail_steps} wall_ns={time_ns()}", flush=True)\n',
        '              f"step={_replay_tail_steps} wall_ns={time_ns()} idle_constant={int(reused_idle)}", flush=True)\n',
    )
    wrapper = replace_one(
        wrapper,
        """            out = routed_mega_moe(hidden_states, topk_output, dispatch_rows=replay_rows)
            _note_replay_tail_moe(layer, replay_rows, hidden_states.shape[0])
""",
        """            reused_idle = replay_rows == 32 and hidden_states.shape[0] == 0
            if reused_idle:
                out = routed_mega_moe.forward_idle_replay_tail(hidden_states)
            else:
                out = routed_mega_moe(hidden_states, topk_output, dispatch_rows=replay_rows)
            _note_replay_tail_moe(layer, replay_rows, hidden_states.shape[0], reused_idle)
""",
    )
    return dict(zip(MOUNTED, (routed, wrapper)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routed", "wrapper", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    result = emit(args.routed.read_bytes(), args.wrapper.read_bytes())
    for name, value in result.items():
        compile(value, name, "exec")
        (args.output / name).write_text(value)
    print(json.dumps({"output_sha256": {name: digest(src.encode()) for name, src in result.items()}}, indent=2))


if __name__ == "__main__":
    main()
