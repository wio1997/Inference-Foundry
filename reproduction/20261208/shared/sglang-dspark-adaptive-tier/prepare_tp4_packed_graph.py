"""Render the pinned A3 DSpark target graph with aligned sub-20-row buckets."""

import argparse
import ast
from bisect import bisect_left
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


def render(source):
    if sha256(source).hexdigest() != NATIVE_SHA:
        raise ValueError("Unexpected native target graph runner")
    code = source.decode()
    anchor = "    DpPaddingMode,\n"
    assert code.count(anchor) == 1 and code.count(NATIVE_GRID) == 1
    code = code.replace(anchor, anchor + "    get_cuda_graph_batch_size_alignment,\n")
    code = code.replace(NATIVE_GRID, PACKED_GRID)
    compile(code, GRAPH_MOUNT, "exec")
    return code


def check(source):
    rendered = render(source)
    methods = {node.name: node for node in ast.walk(ast.parse(rendered)) if isinstance(node, ast.FunctionDef)}
    selected = [methods[name] for name in ("_build_ragged_verify_token_buckets", "_ragged_capture_slots")]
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
    return {"scope": "Pinned source and CPU graph admission fixtures. Device capture and replay require a separate run.",
            "native_sha256": NATIVE_SHA, "candidate_sha256": sha256(rendered.encode()).hexdigest(),
            "packed_row_buckets": grid[:4], "preserved_native_buckets_in_fixture": native}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.source.read_bytes()), indent=2))
