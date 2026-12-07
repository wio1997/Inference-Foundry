"""Check exact per-vector INT8 representability after the actual xLLM FP4 QDQ."""

import argparse
import ast
import json
from pathlib import Path

import torch


def load_qdq(path):
    functions = {"_log2_ceil", "_pow2", "_e2m1_tables", "_round_e2m1", "_fp4_act_qdq_e8m0_tile"}
    nodes = []
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and
               (target.id.startswith("_E2M1_") or target.id in {"_FP4_E8M0_AMAX_FLOOR", "_FP4_E2M1_MAX"})
               for target in targets):
            nodes.append(node)
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope["_fp4_act_qdq_e8m0_tile"]


def pack_exact(source):
    values = source.float()
    maximum = values.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(maximum.clamp_min(2.0 ** -80) / 127))
    scale = torch.exp2(exponent.clamp(min=-24, max=15)).to(torch.float16)
    quant = torch.round(values / scale.float()).clamp(-127, 127).to(torch.int8)
    rebuilt = quant.float() * scale.float()
    exact = (values == rebuilt).all(dim=-1) & torch.isfinite(values).all(dim=-1)
    return quant, scale, exact


def evaluate(qdq, scales):
    def fixture(shape):
        raw = torch.randn((*shape, 4, 32), dtype=torch.float32) * (torch.tensor(scales).view(4, 1) / 8)
        return qdq(raw.flatten(-2).to(torch.bfloat16), 32)

    queries = fixture((128, 32))
    keys = fixture((8192,))
    q, qs, q_ex = pack_exact(queries)
    k, ks, k_ex = pack_exact(keys)
    exact_heads, = q_ex.flatten().nonzero(as_tuple=True)
    exact_keys, = k_ex.nonzero(as_tuple=True)
    assert exact_heads.numel() and exact_keys.numel()
    exact_heads = exact_heads[:256]
    exact_keys = exact_keys[:256]
    expected = queries.flatten(0, 1)[exact_heads].float() @ keys[exact_keys].float().T
    integer_dot = q.flatten(0, 1)[exact_heads].float() @ k[exact_keys].float().T
    actual = integer_dot * qs.flatten(0, 1)[exact_heads].float() * ks[exact_keys, 0].float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {
        "fixture_group_scales": scales, "query_heads_exact": int(q_ex.sum()), "query_heads_total": q_ex.numel(),
        "all_heads_exact_query_rows": int(q_ex.all(dim=-1).sum()), "query_rows_total": len(queries),
        "key_rows_exact": int(k_ex.sum()), "key_rows_total": len(keys),
        "all_rows_exact_128_key_pages": int(k_ex.view(-1, 128).all(dim=-1).sum()),
        "key_pages_total": k_ex.numel() // 128, "exact_reconstructed_dots_checked": int(expected.numel()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(54805)
    qdq = load_qdq(args.model_source)
    _, _, exact = pack_exact(torch.tensor([[6, 2.0 ** -5], [6, 0.125], [0, 0]], dtype=torch.bfloat16))
    assert exact.tolist() == [False, True, True]
    results = [evaluate(qdq, scales) for scales in ((1, 1, 1, 1), (1, 2, 0.5, 1), (1, 0.25, 2, 0.5))]
    print(json.dumps(results))


if __name__ == "__main__":
    main()
