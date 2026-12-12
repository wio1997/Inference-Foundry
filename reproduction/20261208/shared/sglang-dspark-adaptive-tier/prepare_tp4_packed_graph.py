"""Render the pinned A3 DSpark target graph with aligned sub-20-row buckets."""

import argparse
import ast
from bisect import bisect_left
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


GRAPH_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
NATIVE_SHA = "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"
GRAPH_OPTION = "SGLANG_TASK18_TP4_PACKED_GRAPH"

NATIVE_GRID = """        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})
        assert buckets and buckets[0] > 0, f"{buckets=}"
        return buckets
"""

PACKED_GRID = NATIVE_GRID.replace(
    "        return buckets\n",
    f'''        if os.environ.get("{GRAPH_OPTION}") != "1":
            return buckets
        parallel = get_parallel()
        if (
            str(self.device).split(":", 1)[0] != "npu"
            or not self.model_runner.spec_algorithm.is_dspark()
            or not parallel.attn_dp_enabled
            or parallel.attn_tp_size != 4
            or parallel.attn_cp_size != 1
            or not self.require_mlp_tp_gather
            or self.enable_two_batch_overlap
            or self.captured_req_width != 5
            or buckets[0] != 20
            or envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get()
        ):
            return buckets
        alignment = get_cuda_graph_batch_size_alignment(
            gathered_buffer_required=self.require_gathered_buffer,
        )
        if alignment != 4:
            return buckets
        # The packed graph uses aligned token rows, including where a bucket
        # with a fixed number of rows per request cannot be captured.
        return list(range(alignment, buckets[0], alignment)) + buckets
''',
)

NATIVE_CAPTURE = """        # Reverse so cuda graphs share memory better.
        capture_range = (
            tqdm.tqdm(list(reversed(self.capture_bs)))
            if get_parallel().tp_rank == 0
            else reversed(self.capture_bs)
        )
        lora_variants = ("lora", "nolora") if self.record_nolora_graph else (None,)
        for bs in capture_range:
"""

PACKED_CAPTURE = """        # Capture larger shapes first so that smaller shapes can reuse memory.
        shapes = [(bs, bs * self.captured_req_width) for bs in self.capture_bs]
        if self.ragged_verify_mode:
            smallest_bs, native_rows = shapes[0]
            packed_shapes = [(smallest_bs, rows) for rows in self.capture_num_tokens if rows < native_rows]
            shapes = packed_shapes + shapes
        capture_range = (
            tqdm.tqdm(list(reversed(shapes)))
            if get_parallel().tp_rank == 0
            else reversed(shapes)
        )
        lora_variants = ("lora", "nolora") if self.record_nolora_graph else (None,)
        for bs, num_tokens in capture_range:
"""


def render(source):
    if sha256(source).hexdigest() != NATIVE_SHA:
        raise ValueError("Unexpected native target graph runner")
    code = source.decode()
    anchor = "    DpPaddingMode,\n"
    native_shape = """        attention_variant: Optional[str] = None,
    ):
        num_tokens = size * self.captured_req_width
"""
    capture_call = """                                    attention_variant,
                                )
        _set_capture_attention_variant(None)
"""
    changes = [
        (anchor, anchor + "    get_cuda_graph_batch_size_alignment,\n"),
        (NATIVE_GRID, PACKED_GRID),
        (NATIVE_CAPTURE, PACKED_CAPTURE),
        ("num_tokens=bs * self.captured_req_width,", "num_tokens=num_tokens,"),
        (capture_call, capture_call.replace("                                    attention_variant,\n",
                                           "                                    attention_variant,\n                                    num_tokens=num_tokens,\n")),
        (native_shape, """        attention_variant: Optional[str] = None,
        *,
        num_tokens: Optional[int] = None,
    ):
        if num_tokens is None:
            num_tokens = size * self.captured_req_width
"""),
    ]
    for before, after in changes:
        assert code.count(before) == 1
        code = code.replace(before, after)
    compile(code, GRAPH_MOUNT, "exec")
    return code


def check(source):
    rendered = render(source)
    methods = {node.name: node for node in ast.walk(ast.parse(rendered)) if isinstance(node, ast.FunctionDef)}
    selected = [methods[name] for name in ("_build_ragged_verify_token_buckets", "_ragged_capture_slots", "_capture_one_stream")]
    environment = {GRAPH_OPTION: "1"}
    parallel = SimpleNamespace(attn_dp_enabled=True, attn_tp_size=4, attn_cp_size=1)
    alignment = 4
    uniform = False

    def graph_alignment(*, gathered_buffer_required):
        assert gathered_buffer_required
        return alignment

    scope = {"get_parallel": lambda: parallel, "os": SimpleNamespace(environ=environment),
             "get_cuda_graph_batch_size_alignment": graph_alignment,
             "envs": SimpleNamespace(SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE=SimpleNamespace(get=lambda: uniform))}
    exec(compile(ast.Module(body=selected, type_ignores=[]), GRAPH_MOUNT, "exec"), scope)
    native = [20, 40]
    runner = SimpleNamespace(capture_bs=[4, 8], max_bs=8, captured_req_width=5, device="npu:0",
                             require_mlp_tp_gather=True, require_gathered_buffer=True, enable_two_batch_overlap=False,
                             model_runner=SimpleNamespace(spec_algorithm=SimpleNamespace(is_dspark=lambda: True)))
    buckets = scope["_build_ragged_verify_token_buckets"]
    slots = scope["_ragged_capture_slots"]
    grid = buckets(runner)
    assert grid == [4, 8, 12, 16, *native]
    for rows in grid:
        assert rows % 4 == 0 and 1 <= slots(runner, rows) <= rows <= slots(runner, rows) * 5
    for live_rows, expected in ((4, 4), (5, 8), (9, 12), (10, 12), (15, 16), (19, 20), (20, 20)):
        assert grid[bisect_left(grid, live_rows)] == expected
    for field, value in (("device", "cuda:0"), ("captured_req_width", 6),
                         ("require_mlp_tp_gather", False), ("enable_two_batch_overlap", True)):
        fallback = SimpleNamespace(**{**vars(runner), field: value})
        assert buckets(fallback) == [bs * fallback.captured_req_width for bs in runner.capture_bs]
    uniform = True
    assert buckets(runner) == native
    uniform = False
    alignment = 8
    assert buckets(runner) == native
    alignment = 4
    parallel.attn_cp_size = 2
    assert buckets(runner) == native
    parallel.attn_cp_size = 1
    environment.clear()
    assert buckets(runner) == native

    requests, captures = [], []

    def prepare_forward(model, *, enable_compile, num_tokens, tp_group):
        requests.append(num_tokens)
        return nullcontext()

    def capture(bs, forward, variant_label, attention_variant, *, num_tokens):
        captures.append((bs, num_tokens))

    parallel.tp_rank = 1
    parallel.tp_group = object()
    scope.update({"get_available_gpu_memory": lambda *args, **kwargs: 0,
                  "capture_lora_variant": lambda _: nullcontext(), "capture_logits_variant": lambda _: nullcontext(),
                  "_set_capture_attention_variant": lambda _: None})
    runner.model_runner.device = "npu"
    runner.model_runner.gpu_id = 0
    runner.model_runner.model = None
    runner.record_nolora_graph = False
    runner._attention_varies_at = lambda _: False
    runner.logits_graph_variants = (None,)
    runner._set_profile_trace_tag = lambda *args: None
    runner.compile_bs = []
    runner.backend = SimpleNamespace(prepare_capture_forward=prepare_forward)
    runner.capture_one_shape = capture
    runner.capture_num_tokens = grid
    runner.ragged_verify_mode = True
    scope["_capture_one_stream"](runner)
    assert captures == [(8, 40), (4, 20), (4, 16), (4, 12), (4, 8), (4, 4)]
    assert requests == list(reversed(grid))
    requests.clear()
    captures.clear()
    runner.ragged_verify_mode = False
    scope["_capture_one_stream"](runner)
    assert requests == [40, 20] and captures == [(8, 40), (4, 20)]
    return {"scope": "Pinned source and CPU admission and capture traversal fixtures. Device capture and replay require a separate run.",
            "native_sha256": NATIVE_SHA, "candidate_sha256": sha256(rendered.encode()).hexdigest(),
            "packed_row_buckets": grid[:4], "preserved_native_buckets_in_fixture": native,
            "packed_capture_order_in_fixture": list(reversed(grid))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.source.read_bytes()), indent=2))
