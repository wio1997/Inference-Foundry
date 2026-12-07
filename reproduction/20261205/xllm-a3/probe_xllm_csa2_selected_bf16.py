"""Compare bounded dense with selected BF16 gather for long CSA2 Prefill."""

import ast
import json
from pathlib import Path
import statistics
import sys

import torch
import torch_npu


def get_ops(path):
    functions = {"_csa2_prefill_tile_rows", "_csa2_prefill_weighted_attention",
                 "_csa2_prefill_probabilities_", "_csa2_selected_prefill_tile",
                 "_picked_row_mask", "_window_visible_idxs"}
    constants = {"_ATTENTION_QUERY_TILE", "_PREFILL_SCORE_TILE_ELEMENTS",
                 "_SELECTED_PREFILL_QUERY_TILE", "_NEG_INF_FLOOR"}
    selected = []
    for node in ast.parse(Path(path).read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            selected.append(node)
    scope = {"torch": torch}
    exec(compile(ast.Module(body=selected, type_ignores=[]), path, "exec"), scope)
    return scope


def measure(fn, repeats):
    elapsed, allocation = [], []
    for _ in range(repeats):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        torch.npu.synchronize()
        elapsed.append(a.elapsed_time(b))
        allocation.append(torch.npu.max_memory_allocated() - before)
        del out
    return elapsed, allocation


def case(dense, selected, rows, prefix, ratio):
    window, heads, hidden = 128, 16, 512
    device = "npu:0"
    compressed = (prefix + rows) // ratio
    page_rows = window + rows + compressed
    keys = torch.randn((page_rows, hidden), device=device, dtype=torch.bfloat16).mul_(0.25)
    query = torch.randn((rows, heads, hidden), device=device, dtype=torch.bfloat16).mul_(0.25)
    sinks = torch.randn(heads, device=device, dtype=torch.float32)
    topk = torch.randint(0, max(1, prefix // ratio), (rows, 512), device=device, dtype=torch.int64)
    topk.add_(window + rows)
    topk[:, 0] = topk[:, 1]
    topk[:, 2], topk[:, 3] = -1, page_rows
    first = torch.tensor(prefix - window, device=device, dtype=torch.int64)
    positions = torch.arange(prefix, prefix + rows, device=device)
    cols = torch.arange(prefix - window, prefix + rows, device=device)
    offsets = torch.arange(window, device=device)
    scale = hidden ** -0.5
    block = dense["_csa2_prefill_tile_rows"](heads, page_rows)

    def full():
        out = torch.empty_like(query)
        full_keys = keys.float()
        for i in range(0, rows, block):
            sl = slice(i, i + block)
            swa = dense["_window_visible_idxs"](positions[sl], cols, window)
            idx = torch.cat((swa, topk[sl]), -1)
            row_mask = dense["_picked_row_mask"](idx, page_rows)
            out[sl] = dense["_csa2_prefill_weighted_attention"](query[sl], full_keys, row_mask, scale, sinks)
        return out

    def only_selected():
        out = torch.empty_like(query)
        tile = selected["_SELECTED_PREFILL_QUERY_TILE"]
        for i in range(0, rows, tile):
            sl = slice(i, i + tile)
            out[sl] = selected["_csa2_selected_prefill_tile"](
                query[sl], keys, positions[sl], first, offsets, topk[sl], scale, sinks,
            )
        return out

    a, b = full(), only_selected()
    torch.testing.assert_close(a, b, rtol=0.015, atol=0.002)
    error = (a.float() - b.float()).abs().max().item()
    del a, b
    before, mb = measure(full, 2)
    trial, mt = measure(only_selected, 4)
    after, ma = measure(full, 2)
    return {
        "prefix": prefix, "query_rows": rows, "head_dim": hidden, "heads": heads,
        "compress_ratio": ratio, "compressed_keys": compressed,
        "dense_tile": block, "dense_before_ms": before, "selected_ms": trial, "dense_after_ms": after,
        "dense_median_ms": statistics.median(before + after),
        "selected_median_ms": statistics.median(trial),
        "max_abs_bf16_error": error, "dense_peak_extra_bytes": max(mb + ma),
        "selected_peak_extra_bytes": max(mt),
    }


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(4917)
    dense, selected = (get_ops(path) for path in sys.argv[1:])
    # Include the existing short negative control, both boundary ratios,
    # and the longest frozen input at both compression ratios.
    for rows, prefix, ratio in ((512, 32768, 2), (512, 65024, 1),
                                (512, 130560, 2), (512, 261632, 2),
                                (512, 261632, 1), (2048, 129024, 1)):
        print(json.dumps(case(dense, selected, rows, prefix, ratio)), flush=True)


if __name__ == "__main__":
    main()
