"""Prepare a pure-prefill-only dispatch from the exact scheduler sources."""

import argparse
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


PINS = {
    "dp_attn.py": "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54",
    "scheduler.py": "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990",
    "fuseep_dsv41.py": "7cfe9e3be813429694e8f6fbb4c0ea5dd04735530cc8697e6e9e6b77c1f8b069",
}


def replace(source, old, new):
    assert source.count(old) == 1, old[:100]
    return source.replace(old, new)


def patch_dp(source):
    # Unknown local state (e.g. gathers outside batch selection) votes to
    # retain the incumbent. No extra device transfer or collective is added.
    for old, new in (
        ("    drain_state: int = 0\n\n    # some gathered elements",
         "    drain_state: int = 0\n    no_running_decode: bool = False\n\n    # some gathered elements"),
        ("                self.drain_state,\n", "                self.drain_state,\n                int(self.no_running_decode),\n"),
        ("                DRAIN_STATE_NO_LISTENER,  # drain_state\n",
         "                DRAIN_STATE_NO_LISTENER,  # drain_state\n                0,  # no_running_decode: unknown\n"),
        ("def _update_gather_batch(\n", '''def _known_no_running_decode(info):
    return info is not None and info.shape[1] == 14 and bool((info[:, 13] == 1).all())


def _update_gather_batch(
'''),
        ("    if not require_mlp_tp_gather:\n        batch.global_num_tokens",
         "    batch.task18_no_global_decode = _known_no_running_decode(mlp_sync_info.tp0_info_cpu)\n"
         "    if not require_mlp_tp_gather:\n        batch.global_num_tokens"),
        ("    drain_column: Optional[DPDrainColumn] = None,\n):",
         "    drain_column: Optional[DPDrainColumn] = None,\n    local_decode_active: Optional[bool] = None,\n):"),
        ("        drain_state=drain_column.local if drain_column is not None else 0,\n",
         "        drain_state=drain_column.local if drain_column is not None else 0,\n"
         "        no_running_decode=local_decode_active is False,\n"),
        ("    def prepare_mlp_sync_batch(self, local_batch: ScheduleBatch):",
         "    def prepare_mlp_sync_batch(self, local_batch: ScheduleBatch, local_decode_active: Optional[bool] = None):"),
        ("            drain_column=drain_column,\n", "            drain_column=drain_column,\n"
                                                    "            local_decode_active=local_decode_active,\n"),
        ("        need_sync: Optional[bool] = None,\n    ) -> Optional[ScheduleBatch]:",
         "        need_sync: Optional[bool] = None,\n        local_decode_active: Optional[bool] = None,\n"
         "    ) -> Optional[ScheduleBatch]:"),
        ("            batch = self.prepare_mlp_sync_batch(batch)\n",
         "            batch = self.prepare_mlp_sync_batch(batch, local_decode_active=local_decode_active)\n"),
    ):
        source = replace(source, old, new)
    return source


def patch_scheduler(source):
    old = """                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
"""
    new = """                        # FIXME: pp is not compatible with overlap
                        if getattr(batch, "task18_no_global_decode", False):
                            from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import pure_prefill_wave_scope

                            with pure_prefill_wave_scope():
                                batch_result = self.model_worker.forward_batch_generation(
                                    batch, **fwd_kwargs
                                )
                        else:
                            batch_result = self.model_worker.forward_batch_generation(
                                batch, **fwd_kwargs
                            )
"""
    source = replace(source, old, new)
    source = replace(source,
                     "            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)\n",
                     "            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(\n"
                     "                new_batch, local_decode_active=not running_batch.is_empty()\n"
                     "            )\n")
    return replace(source, "            ret, need_sync=need_mlp_sync\n",
                   "            ret, need_sync=need_mlp_sync, local_decode_active=not running_batch.is_empty()\n")


def patch_wrapper(source):
    if "from contextvars import ContextVar\n" not in source:
        source = replace(source, "from contextlib import contextmanager, nullcontext\n",
                         "from contextlib import contextmanager, nullcontext\nfrom contextvars import ContextVar\n")
    source = replace(source, "_two_wave_steps = 0\n", '''_two_wave_steps = 0
_pure_prefill_wave = ContextVar("task18_pure_prefill_wave", default=False)


@contextmanager
def pure_prefill_wave_scope():
    token = _pure_prefill_wave.set(True)
    try:
        yield
    finally:
        _pure_prefill_wave.reset(token)
''')
    source = replace(source, "        if (exact and type(layer.layer_id)",
                     "        if (_pure_prefill_wave.get() and exact and type(layer.layer_id)")
    return source


def check(source):
    tree = ast.parse(source)
    selector, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_known_no_running_decode")
    space = {}
    exec(compile(ast.Module(body=[selector], type_ignores=[]), "decode-agreement-fixture", "exec"), space)
    decide = space["_known_no_running_decode"]

    class Votes:
        def __init__(self, votes, width):
            self.votes = votes
            self.shape = (len(votes), width)

        def __getitem__(self, key):
            assert key == (slice(None), 13)
            return self

        def __eq__(self, value):
            return SimpleNamespace(all=lambda: all(x == value for x in self.votes))

    assert decide(Votes([1, 1, 1, 1], 14))
    assert not decide(Votes([1, 1, 0, 1], 14))
    assert not decide(Votes([1, 1, 1, 1], 13))
    assert not decide(None)
    return 4


def check_packet(legacy, candidate):
    def get_fields(code):
        tree = ast.parse(code)
        owner, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MLPSyncBatchInfo")
        methods = [node for node in owner.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("_get_local_tensor", "_get_fallback_tensor")]
        assert len(methods) == 2
        world = {"torch": SimpleNamespace(int64=0, Tensor=list, tensor=lambda data, **_: data),
                 "ForwardMode": SimpleNamespace(IDLE=SimpleNamespace(value=0)), "DRAIN_STATE_NO_LISTENER": 0}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "dp-packet-fixture", "exec"), world)
        return world["_get_local_tensor"], world["_get_fallback_tensor"]

    old, old_fallback = get_fields(legacy)
    new, new_fallback = get_fields(candidate)
    sample = SimpleNamespace(num_tokens=8192, num_tokens_for_logprob=1, can_run_decode_cuda_graph=False,
                             is_extend_in_batch=True, local_can_run_tbo=True, local_forward_mode=1,
                             can_run_prefill_cuda_graph=True, prefill_cuda_graph_max_prefix_len=131072,
                             can_run_draft_cuda_graph=False, is_health_check=False, attention_pairs=200000,
                             is_shutting_down=False, drain_state=0, no_running_decode=True)
    original = old(sample, "cpu")
    assert len(original) == 13 and new(sample, "cpu") == original + [1]
    sample.no_running_decode = False
    assert new(sample, "cpu") == original + [0]
    assert new_fallback(sample, "cpu") == old_fallback(sample, "cpu") + [0]


def check_scope(source):
    nodes = [node for node in ast.parse(source).body
             if ((isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_pure_prefill_wave"
                                                       for t in node.targets))
                 or (isinstance(node, ast.FunctionDef) and node.name == "pure_prefill_wave_scope"))]
    assert len(nodes) == 2
    env = {"contextmanager": contextmanager, "ContextVar": ContextVar}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pure-prefill-scope-fixture", "exec"), env)
    active = env["_pure_prefill_wave"]
    assert not active.get()
    try:
        with env["pure_prefill_wave_scope"]():
            assert active.get()
            raise RuntimeError("fixture")
    except RuntimeError:
        assert not active.get()


def prepare(source_dir, output):
    renderers = {"dp_attn.py": patch_dp, "scheduler.py": patch_scheduler, "fuseep_dsv41.py": patch_wrapper}
    receipts = {}
    for name, render in renderers.items():
        raw = (source_dir / name).read_bytes()
        assert sha256(raw).hexdigest() == PINS[name]
        code = render(raw.decode())
        compile(code, name, "exec")
        (output / name).write_text(code)
        receipts[name] = sha256(code.encode()).hexdigest()
    dp = (output / "dp_attn.py").read_text()
    check_packet((source_dir / "dp_attn.py").read_text(), dp)
    check_scope((output / "fuseep_dsv41.py").read_text())
    return {"scope": "Source and CPU agreement preflight only. The two-wave path requires all DP ranks to report no running requests.",
            "source_sha256": PINS, "generated_sha256": receipts, "agreement_fixtures": check(dp),
            "baseline_packet_columns_preserved": 13, "experimental_packet_columns": 14,
            "scope_clears_after_exception": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output), indent=2))
