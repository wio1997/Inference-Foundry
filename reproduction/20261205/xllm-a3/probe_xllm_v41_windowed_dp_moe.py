"""Exercise the actual Python forward entry with simulated DP collectives."""

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def functions_from(path, namespace):
    tree = ast.parse(Path(path).read_text())
    moe = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4MoE")
    names = {"forward", "_forward_dp_windows"}
    methods = [node for node in moe.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def experts(hidden, token_ids):
    output = hidden + 2
    return output if token_ids is None else output + token_ids[:, None].remainder(13)


def fixture(source, counts, hash_routing=False, graph=False, target_verify=False):
    hidden = [
        torch.arange(rank * 32, rank * 32 + rows * 4, dtype=torch.float32).reshape(rows, 4).bfloat16()
        for rank, rows in enumerate(counts)
    ]
    inputs = [torch.arange(rows // 2)[None, :] + rank * 11 for rank, rows in enumerate(counts)]
    ids = [row.view(-1).repeat_interleave(2) for row in inputs]
    expected = experts(torch.cat(hidden), torch.cat(ids) if hash_routing else None)
    all_window_sizes = []
    for rank, rows in enumerate(counts):
        calls, regular_calls = [], []

        def dp_all_gather(local, sizes, caller):
            is_ids = local.ndim == 1
            start = 1024 * sum(kind == is_ids for kind, _ in calls)
            assert caller == rank
            assert list(sizes) == [min(1024, max(0, count - start)) for count in counts]
            sections = [data[start:start+1024] for data in (ids if is_ids else hidden)]
            assert torch.equal(local, sections[rank])
            calls.append((is_ids, list(sizes)))
            return torch.cat(sections)

        def dp_gather_tokens(local, size, caller):
            assert len(counts) == size and caller == rank
            full = ids if local.ndim == 1 else hidden
            assert torch.equal(local, full[rank])
            regular_calls.append(local.ndim)
            start = sum(counts[:rank])
            return torch.cat(full), SimpleNamespace(scatter=lambda x: x.narrow(0, start, rows))

        metadata = SimpleNamespace(dp_execution_token_counts=counts)
        if target_verify is not None:
            metadata.is_target_verify = target_verify
        namespace = dict(
            torch=torch,
            distributed=SimpleNamespace(dp_all_gather=dp_all_gather),
            dp_gather_tokens=dp_gather_tokens,
            in_acl_graph=lambda: graph,
            get_forward_context=lambda: SimpleNamespace(metadata=metadata),
        )
        methods = functions_from(source, namespace)
        model = SimpleNamespace(
            hash_layer=hash_routing, dp_size=len(counts), dp_rank=rank, w4a8_dynamic=False,
            moe_tp_size=1, cfg=SimpleNamespace(model_type="deepseek_v41"),
            _forward_gathered_experts=experts,
        )
        model._forward_dp_windows = methods["_forward_dp_windows"].__get__(model)
        actual = methods["forward"](model, hidden[rank], inputs[rank])
        start = sum(counts[:rank])
        assert torch.equal(actual, expected.narrow(0, start, rows))
        should_window = max(counts) > 2048 and not graph and not target_verify
        if should_window:
            window_sizes = [sizes for is_ids, sizes in calls if not is_ids]
            assert not regular_calls and len(window_sizes) == (max(counts)+1023)//1024
            assert sum(is_ids for is_ids, _ in calls) == hash_routing * len(window_sizes)
            if not all_window_sizes:
                all_window_sizes = window_sizes
            assert all_window_sizes == window_sizes
        else:
            assert regular_calls == ([2, 1] if hash_routing else [2]) and not calls
    return {
        "dp_rows": counts, "hash_ids": hash_routing, "graph": graph, "target_verify": target_verify,
        "window_sizes": all_window_sizes, "equal_output_and_rank_order": True,
    }


if __name__ == "__main__":
    source = sys.argv[1]
    print(json.dumps([
        fixture(source, [8242, 8192, 1872, 2], hash_routing=True),
        fixture(source, [4098, 4098, 4098, 4098], target_verify=None),
        fixture(source, [2048, 1024, 6, 2], hash_routing=True, target_verify=None),
        fixture(source, [4096, 4, 2048, 8], graph=True),
        fixture(source, [4096, 4, 2048, 8], target_verify=True),
    ]), flush=True)
