"""Compare the bounded CSA2 dense Prefill score path on Ascend."""

import ast
import json
from pathlib import Path
import sys

import torch
import torch_npu


def load(path):
    names = {"_csa2_prefill_tile_rows", "_csa2_prefill_weighted_attention"}
    constants = {"_NEG_INF_FLOOR", "_ATTENTION_QUERY_TILE", "_PREFILL_SCORE_TILE_ELEMENTS"}
    nodes = []
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            nodes.append(node)
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope["_csa2_prefill_tile_rows"], scope["_csa2_prefill_weighted_attention"]


def baseline(query, keys, row_mask, scale, sinks):
    scores = torch.einsum("shd,nd->shn", query.float(), keys)
    scores = scores * scale
    scores = scores.masked_fill(~row_mask.unsqueeze(1), -float("inf"))
    row_max = scores.amax(dim=-1).clamp_min(-1e30)
    probs = torch.exp(scores - row_max.unsqueeze(-1))
    sum_exp = probs.sum(dim=-1)
    if sinks is not None:
        sum_exp = sum_exp + torch.exp(sinks - row_max)
    result = torch.einsum("shn,nd->shd", probs, keys)
    return result / sum_exp.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)


def collect(fn):
    y = fn()
    del y
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    torch.npu.synchronize()
    return out, {"device_ms": start.elapsed_time(end),
                 "additional_peak_allocated_bytes": torch.npu.max_memory_allocated() - before}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(33024)
    tile_for, candidate = load(Path(sys.argv[1]))
    checks = []
    for rows, nkeys, sink in ((256, 16384, False), (257, 33024, True)):
        q = torch.randn((rows, 16, 512), dtype=torch.bfloat16, device="npu:0")
        kv = torch.randn((nkeys, 512), dtype=torch.bfloat16, device="npu:0").float()
        positions = torch.arange(nkeys, device="npu:0")[None, :]
        offsets = torch.arange(rows, device="npu:0")[:, None]
        mask = (positions % 17 == offsets % 17) & (positions < nkeys - rows + offsets)
        mask[0].fill_(False)
        sinks = torch.randn((16,), dtype=torch.float32, device="npu:0") if sink else None
        scale = 512 ** -0.5
        width = tile_for(16, nkeys)
        assert 0 < width <= 256 and width * 16 * nkeys * 4 <= 128 * 1024**2

        def forward(op, block):
            out = torch.empty_like(q)
            for start in range(0, rows, block):
                sl = slice(start, start + block)
                out[sl] = op(q[sl], kv, mask[sl], scale, sinks).to(torch.bfloat16)
            return out

        a, ma = collect(lambda: forward(baseline, 256))
        b, mb = collect(lambda: forward(candidate, width))
        torch.testing.assert_close(a, b, rtol=0.01, atol=0.001)
        assert (b[0] == 0).all().item() and mb["additional_peak_allocated_bytes"] < ma["additional_peak_allocated_bytes"]
        diff = (a.float() - b.float()).abs()
        checks.append({"queries": rows, "heads": 16, "keys": nkeys, "sinks": sink,
                       "candidate_query_rows_per_tile": width,
                       "max_abs_bf16_error": diff.max().item(), "all_equal": bool((a == b).all().item()),
                       "reference": ma, "candidate": mb})
    print(json.dumps({"checks": checks}))


if __name__ == "__main__":
    main()
