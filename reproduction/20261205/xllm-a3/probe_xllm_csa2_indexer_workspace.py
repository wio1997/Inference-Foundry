"""Compare CSA2 index scoring and packed candidate pools on one 910C device."""

import ast
import json
from pathlib import Path
import sys

import torch
import torch_npu


def load(path):
    functions = {"_indexer_prefill_tile_rows", "_indexer_score", "_select_candidate_blocks",
                 "_expand_candidate_pool", "_picked_row_mask"}
    constants = {"_INDEXER_QUERY_TILE", "_INDEXER_SCORE_TILE_ELEMENTS"}
    nodes = []
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            nodes.append(node)
    env = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env


def observe(fn):
    z = fn()
    del z
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    a.record()
    result = fn()
    b.record()
    torch.npu.synchronize()
    return result, dict(extra_peak_bytes=torch.npu.max_memory_allocated() - before, device_ms=a.elapsed_time(b))


def exercise(original, candidate, rows, keys):
    device = "npu:0"
    q = torch.randn((rows, 32, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((keys, 128), device=device, dtype=torch.bfloat16)
    w = torch.randn((rows, 32), device=device, dtype=torch.bfloat16)
    k[1].copy_(k[0])
    q[0].zero_()
    bounds = torch.arange(keys - rows, keys, device=device, dtype=torch.int64)
    bounds[0] = 0
    cols = torch.arange(keys, device=device)
    new_tile = candidate["_indexer_prefill_tile_rows"](32, keys)
    assert new_tile * 32 * keys * 4 <= 128 * 1024**2

    def score(op, tile, reuse):
        result = torch.empty((rows, keys), device=device, dtype=torch.float32)
        for i in range(0, rows, tile):
            sl = slice(i, i + tile)
            v = op(q[sl], k, w[sl], reuse_score=True) if reuse else op(q[sl], k, w[sl])
            result[sl] = v
        return result

    ref, mr = observe(lambda: score(original["_indexer_score"], 256, False))
    out, mc = observe(lambda: score(candidate["_indexer_score"], new_tile, True))
    torch.testing.assert_close(ref, out, atol=0.002, rtol=0.001)
    max_abs = (ref - out).abs().max().item()
    ref.masked_fill_(cols >= bounds[:, None], -float("inf"))
    out.masked_fill_(cols >= bounds[:, None], -float("inf"))
    # Check storage-format equality using the same scores independently of the
    # two matmul tile shapes, including a fully invisible row and partial key blocks.
    if (keys + 7) // 8 > 16384:
        original_pool = torch.zeros((rows, keys), dtype=torch.bool, device=device)
        original_pool[1:] = original["_select_candidate_blocks"](ref[1:], bounds[1:], 2048, 8)
    else:
        original_pool = original["_select_candidate_blocks"](ref, bounds, 2048, 8)
    torch.npu.synchronize()
    print("original_pool_ready", rows, flush=True)
    packed = candidate["_select_candidate_blocks"](ref, bounds, 2048, 8, packed=True)
    torch.npu.synchronize()
    print("packed_pool_ready", rows, flush=True)
    expanded = candidate["_expand_candidate_pool"](packed, keys, 8)
    torch.npu.synchronize()
    print("expanded_pool_ready", rows, flush=True)
    expanded_cpu = expanded.cpu()
    assert torch.equal(original_pool.cpu(), expanded_cpu) and not bool(expanded_cpu[0].any())
    combined_pool = candidate["_expand_candidate_pool"](
        candidate["_select_candidate_blocks"](out, bounds, 2048, 8, packed=True), keys, 8)
    ref.masked_fill_(~original_pool, -float("inf"))
    out.masked_fill_(~combined_pool, -float("inf"))
    selected = [torch.argsort(s, dim=-1, descending=True, stable=True)[:, :512] for s in (ref, out)]
    n_changed = int((selected[0].sort().values != selected[1].sort().values).sum().item())
    return {"rows":rows,"keys":keys,"index_query_tile":new_tile,"max_abs_fp32_score_error":max_abs,
            "packed_mask_equal":True,"combined_sorted_topk_changed_entries":n_changed,
            "full_pool_bytes":original_pool.numel()*original_pool.element_size(),
            "packed_pool_bytes":packed.numel()*packed.element_size(),"baseline":mr,"candidate":mc}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(41017)
    p = Path(sys.argv[1])
    a, b = load(p / "original.py"), load(p / "fixed/xllm/python/attention/csa2_attention.py")
    for rows, keys in ((259, 24640), (41, 131073)):
        print(json.dumps(exercise(a, b, rows, keys)), flush=True)


if __name__ == "__main__":
    main()
