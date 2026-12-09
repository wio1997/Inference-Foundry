"""Prepare a spare-node FuseEP candidate from the same-host control sources."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

WRAPPER_SHA = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
MODEL_SHA = "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe"

ROUTE_GUARD = '''
# One DP owns at most four EP sender ranks, each with at most 2048 rows.
_BATCH_PREFILL_MAX_RECV = 4 * 2048 * 6
_batch_guard = ContextVar("fuseep_prefill_batch_guard", default=None)
_reported_batch_guard = False


class PrefillRouteCheck:
    def __init__(self, dp_rows, local_dp, device):
        self.dp_rows = tuple(dp_rows)
        self.local_dp = local_dp
        self.errors = torch.zeros(2, dtype=torch.int32, device=device)
        self.layers = 0

    def safe_inputs(self, ids, probs, active, total_experts):
        self.layers += 1
        if self.dp_rows[self.local_dp] == 0:
            # Count any active source in a scheduler-idle DP before masking it.
            self.errors[1].add_(active.sum(dtype=torch.int32))
            active.zero_()
            ids.zero_()
            return probs
        if ids.numel():
            invalid = (ids < 0) | (ids >= total_experts)
            self.errors[0].add_((invalid & active[:, None]).sum(dtype=torch.int32))
            ids.masked_fill_(invalid, 0)
            return probs.masked_fill(invalid, 0)
        return probs

    def check(self, group, dist):
        dist.all_reduce(self.errors, op=dist.ReduceOp.SUM, group=histogram_group(group))
        invalid, unexpected = self.errors.tolist()
        if invalid or unexpected:
            raise ValueError(
                f"FuseEP Prefill batch has {invalid} invalid active expert routes "
                f"and {unexpected} active rows from scheduler-idle DP ranks"
            )


def one_active_prefill_dp(dp_rows, is_extend):
    return (is_extend and dp_rows is not None and len(dp_rows) == 4
            and all(type(rows) is int and rows >= 0 for rows in dp_rows)
            and sum(rows > 0 for rows in dp_rows) == 1 and max(dp_rows) > 128)


@contextmanager
def prefill_route_guard_scope(forward_batch, device):
    global _reported_batch_guard
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

    parallel = get_parallel()
    dp_rows = get_dp_global_num_tokens()
    eligible = (one_active_prefill_dp(dp_rows, get_is_extend_in_batch())
                and tuple(forward_batch.global_num_tokens_cpu or ()) == tuple(dp_rows)
                and forward_batch.tbo_children is None
                and parallel.attn_dp_size == parallel.attn_tp_size == 4
                and not get_is_capture_mode() and not is_in_breakable_cuda_graph())
    if not eligible:
        yield
        return

    import logging
    import torch.distributed as dist

    group = parallel.moe_ep_group.device_group
    if group.size() != 16:
        yield
        return
    state = PrefillRouteCheck(dp_rows, parallel.attn_dp_rank, device)
    token = _batch_guard.set(state)
    try:
        yield
        # The layer stack has exited. Guard outputs before any caller can use them.
        state.check(group, dist)
        if state.layers and not _reported_batch_guard:
            logging.getLogger(__name__).info(
                "FuseEP batch route guard rank=%s layers=%s dp_rows=%s local_dp=%s",
                dist.get_rank(), state.layers, state.dp_rows, state.local_dp,
            )
            _reported_batch_guard = True
    finally:
        _batch_guard.reset(token)


'''


def replacement(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one supported replacement for {old[:80]}")
    return source.replace(old, new, 1)


def bind(wrapper, model):
    wrapper = replacement(wrapper, "from contextlib import contextmanager, nullcontext\n",
                          "from contextlib import contextmanager, nullcontext\nfrom contextvars import ContextVar\n")
    wrapper = replacement(wrapper, "def _exact_owner_capacity(",
                          ROUTE_GUARD + "def _exact_owner_capacity(")
    wrapper = replacement(wrapper,
                          "    if capacity <= 0:\n        raise ValueError('An explicit positive received-row capacity is required')",
                          "    configured_capacity = capacity\n"
                          "    if capacity <= 0:\n        raise ValueError('An explicit positive received-row capacity is required')")
    wrapper = replacement(wrapper,
                          "        if exact:\n            capacity = exact_received_capacity",
                          "        state = _batch_guard.get() if exact else None\n"
                          "        if (state is not None and tuple(global_tokens) == state.dp_rows\n"
                          "                and configured_capacity >= _BATCH_PREFILL_MAX_RECV):\n"
                          "            capacity = _BATCH_PREFILL_MAX_RECV\n"
                          "            probs = state.safe_inputs(ids, probs, active, layer.num_experts)\n"
                          "        elif exact:\n            capacity = exact_received_capacity")
    model = replacement(model,
                        "        if not _is_cuda:\n            return self._forward_impl(\n"
                        "                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors\n"
                        "            )\n        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope\n",
                        "        if not _is_cuda:\n"
                        "            if _is_npu:\n"
                        "                from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import prefill_route_guard_scope\n\n"
                        "                with prefill_route_guard_scope(forward_batch, input_ids.device):\n"
                        "                    return self._forward_impl(\n"
                        "                        input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors\n"
                        "                    )\n"
                        "            return self._forward_impl(\n"
                        "                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors\n"
                        "            )\n        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope\n")
    imports = (alias.name for node in ast.parse(model).body if isinstance(node, ast.ImportFrom)
               for alias in node.names)
    if "_is_npu" not in imports:
        raise ValueError("NPU platform predicate differs from the supported source")
    return wrapper, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wrapper", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sources = [args.wrapper.read_bytes(), args.model.read_bytes()]
    digests = [sha256(s).hexdigest() for s in sources]
    if digests != [WRAPPER_SHA, MODEL_SHA]:
        raise ValueError(f"Same-host control source hashes differ: {digests}")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for source, changed in zip((args.wrapper, args.model), bind(*(s.decode() for s in sources))):
        compile(changed, source.name, "exec")
        dest = args.output / source.name
        dest.write_text(changed)
        receipt[source.name] = {"base":sha256(source.read_bytes()).hexdigest(),
                                 "candidate":sha256(dest.read_bytes()).hexdigest()}
    (args.output / "binding.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
