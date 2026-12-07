"""Update stale constructor calls in the pinned graph test fixture."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path


SOURCE_SHA256 = "da677fac170a109c91c71519686ac96ab992f5314f66d72518baaba42d0dc6b5"
CHANGES = {
    "_make_csa2_backend": (
        ("        num_heads=cfg.n_heads,",
         "        num_heads=cfg.n_heads,\n        attn_head_dim=cfg.head_dim,"),
        ("        enable_graph=enable_graph,", '        graph_backend="aclgraph" if enable_graph else None,'),
    ),
    "test_dspark_swa_context_graph_preserves_padding_and_matches_eager": (
        (
            """    model = DeepseekV41DSparkForCausalLM(
        {
            **_DSV41_FORWARD_CONFIG,
            "model_path": str(tmp_path),
            "num_nextn_predict_layers": 2,
            "device": str(device),
            "dtype": "bfloat16",
        }
    )""",
            """    config = {
        **_DSV41_FORWARD_CONFIG,
        "model_path": str(tmp_path),
        "num_nextn_predict_layers": 2,
        "dtype": "bfloat16",
    }
    model = DeepseekV41DSparkForCausalLM(*split_parallel_config(config), device)""",
        ),
    ),
    "test_csa2_graph_metadata_reuses_tables_with_live_positions_and_lengths": (
        ("DeepseekV41Config.from_dict(_DSV41_FORWARD_CONFIG)",
         "DeepseekV41Config.from_dict(*split_parallel_config(_DSV41_FORWARD_CONFIG))"),
    ),
    "test_engram_initializes_from_checkpoint_tokenizer": (
        (
            '    model = DeepseekV41Model(DeepseekV41Config.from_dict(config), torch.float32, torch.device("cpu"), config=config)',
            """    config["dtype"] = "float32"
    cfg = DeepseekV41Config.from_dict(*split_parallel_config(config))
    model = DeepseekV41Model(cfg, torch.device("cpu"), config=config)""",
        ),
    ),
}


def prepare(raw):
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the pinned upstream DeepSeek V4.1 test file")
    text = raw.decode()
    lines = text.splitlines(keepends=True)
    selected = [node for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name in CHANGES]
    if {node.name for node in selected} != CHANGES.keys():
        raise ValueError("Expected the reviewed upstream fixture functions")
    for node in reversed(selected):
        start, end = node.lineno - 1, node.end_lineno
        body = "".join(lines[start:end])
        for before, after in CHANGES[node.name]:
            if body.count(before) != 1:
                raise ValueError(f"Unexpected constructor call in {node.name}")
            body = body.replace(before, after, 1)
        lines[start:end] = [body]
    updated = "".join(lines)
    compile(updated, "test_deepseek_v41_model.py", "exec")
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as destination:
        destination.write(prepare(args.source.read_bytes()))
