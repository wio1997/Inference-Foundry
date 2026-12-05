#!/usr/bin/env python3
"""Generate the xLLM V4.1 Engram sidecar outside the shared checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(checkpoint, destination):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from xllm.python.models.deepseek_v41_engram import build_engram_hash_state

    checkpoint = checkpoint.resolve(strict=True)
    destination = destination.resolve(strict=True)
    if destination.is_relative_to(checkpoint):
        raise ValueError("Write the generated sidecar to the task directory")
    config = checkpoint / "config.json"
    tokenizer = checkpoint / "tokenizer.json"
    source_config = json.loads(config.read_bytes())
    effective = {**source_config, **source_config.get("text_config", {})}
    sidecar = destination / "engram_hash_state.bin"
    receipt = destination / "engram_hash_state.json"
    if sidecar.exists() or receipt.exists():
        raise FileExistsError("The target directory already has an Engram sidecar or receipt")

    with tempfile.TemporaryDirectory(prefix="hash-state.", dir=destination) as work:
        pending = Path(work) / sidecar.name
        build_engram_hash_state(str(checkpoint), output_path=str(pending))
        tensors = torch.load(pending, map_location="cpu", weights_only=True)
        token_map = tensors["token_map"]
        multipliers = tensors["multipliers"]
        expected_multipliers = (len(effective["engram_layer_ids"]), effective["engram_max_ngram_size"])
        if token_map.dtype != torch.int32 or tuple(token_map.shape) != (effective["vocab_size"],):
            raise ValueError("The generated token map differs from the checkpoint contract")
        if (int(token_map.min()), int(token_map.max()) + 1) != (0, effective["engram_compressed_vocab_size"]):
            raise ValueError("The generated map has the wrong compressed token range")
        if multipliers.dtype != torch.int64 or tuple(multipliers.shape) != expected_multipliers:
            raise ValueError("The generated multipliers differ from the checkpoint contract")
        if not bool((multipliers.remainder(2) == 1).all()):
            raise ValueError("The generated multipliers must be odd")
        summary = {
            "checkpoint_config_sha256": file_digest(config),
            "tokenizer_sha256": file_digest(tokenizer),
            "sidecar_sha256": file_digest(pending),
            "tokens": token_map.numel(),
            "compressed_tokens": effective["engram_compressed_vocab_size"],
            "multiplier_shape": list(multipliers.shape),
        }
        pending_receipt = Path(work) / receipt.name
        pending_receipt.write_text(json.dumps(summary, indent=2) + "\n")
        pending.replace(sidecar)
        pending_receipt.replace(receipt)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.checkpoint, args.destination), indent=2))
