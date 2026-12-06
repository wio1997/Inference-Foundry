"""Check V4.1 DSpark checkpoint geometry without allocating tensor contents."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def audit(checkpoint: Path) -> dict:
    index_path = checkpoint / "quant_model_weights.safetensors.index.json"
    raw_index = index_path.read_bytes()
    weights = json.loads(raw_index)["weight_map"]
    raw_config = (checkpoint / "config.json").read_bytes()
    meta = json.loads(raw_config)["text_config"]
    count = meta["num_nextn_predict_layers"]
    capture = meta["dspark_target_layer_ids"]
    markov = meta["dspark_markov_rank"]
    hidden, vocab = meta["hidden_size"], meta["vocab_size"]
    if count <= 0 or markov <= 0 or len(set(capture)) != count:
        raise ValueError("Draft-layer count, capture list, and Markov rank disagree")
    if not all(0 <= layer < meta["num_hidden_layers"] for layer in capture):
        raise ValueError("A draft capture layer falls outside the target model")
    present = {int(key.split(".", 2)[1]) for key in weights if key.startswith("mtp.")}
    if present != set(range(count)):
        raise ValueError("Declared draft layers differ from checkpoint tensor prefixes")

    last = f"mtp.{count - 1}"
    expected = {
        "mtp.0.main_proj.weight": [hidden, hidden * count],
        "mtp.0.main_norm.weight": [hidden],
        "mtp.0.embed.weight": [vocab, hidden],
        f"{last}.norm.weight": [hidden],
        f"{last}.head.weight": [vocab, hidden],
        f"{last}.markov_head.embed.weight": [vocab, markov],
        f"{last}.markov_head.head.weight": [vocab, markov],
    }
    headers, tensors = {}, {}
    for key, shape in expected.items():
        path = (checkpoint / weights[key]).resolve(strict=True)
        if path not in headers:
            with path.open("rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                if size > path.stat().st_size - 8:
                    raise ValueError("Invalid safetensors header length")
                headers[path] = json.loads(f.read(size))
        actual = headers[path][key]
        if actual["shape"] != shape:
            raise ValueError(f"{key} has shape {actual['shape']}, expected {shape}")
        tensors[key] = {"shape": shape, "dtype": actual["dtype"]}
    return {
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "index_sha256": hashlib.sha256(raw_index).hexdigest(),
        "draft_layers": count, "capture_layer_ids": capture, "markov_rank": markov,
        "draft_block_size": meta["dspark_block_size"],
        "routed_experts": meta["dspark_n_routed_experts"],
        "experts_per_token": meta["dspark_num_experts_per_tok"],
        "tensor_headers": tensors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoint), indent=2))
