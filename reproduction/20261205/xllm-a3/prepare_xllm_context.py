"""Bind the Foundry context limit while preserving the shared model files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ORIGINAL_CONFIG_SHA256 = '43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7'
FOUNDRY_CONTEXT_LENGTH = 270336
DSPARK_ROOT_FIELDS = ('dspark_noise_token_id', 'dspark_target_layer_ids')


def prepare(checkpoint: Path, model_view: Path, expected_sha: str = ORIGINAL_CONFIG_SHA256,
            runtime_profile: str = 'pr2844', engram_hash_state: Path | None = None) -> None:
    checkpoint = checkpoint.resolve(strict=True)
    original = (checkpoint / 'config.json').read_bytes()
    original_sha = hashlib.sha256(original).hexdigest()
    if original_sha != expected_sha:
        raise ValueError('Unexpected checkpoint config.json SHA-256')
    sidecar_name = 'engram_hash_state.bin'
    sidecar_sha = None
    if engram_hash_state is not None:
        if runtime_profile != 'current' or engram_hash_state.name != sidecar_name:
            raise ValueError('The generated Engram sidecar is for the current xLLM model view')
        engram_hash_state = engram_hash_state.resolve(strict=True)
        sidecar_receipt = json.loads(engram_hash_state.with_suffix('.json').read_bytes())
        sidecar_sha = hashlib.sha256(engram_hash_state.read_bytes()).hexdigest()
        tokenizer_sha = hashlib.sha256((checkpoint / 'tokenizer.json').read_bytes()).hexdigest()
        if (sidecar_receipt['checkpoint_config_sha256'], sidecar_receipt['tokenizer_sha256'],
                sidecar_receipt['sidecar_sha256']) != (original_sha, tokenizer_sha, sidecar_sha):
            raise ValueError('Engram sidecar receipt differs from the sidecar or model inputs')

    config = json.loads(original)
    text_config = config['text_config']
    original_limit = text_config['max_position_embeddings']
    if config['model_type'] != 'deepseek_v41' or original_limit < FOUNDRY_CONTEXT_LENGTH:
        raise ValueError('Checkpoint does not support the required V4.1 context length')
    text_config['max_position_embeddings'] = FOUNDRY_CONTEXT_LENGTH
    if runtime_profile == 'current':
        # The current C++ draft planner reads these keys from the document root.
        for field in DSPARK_ROOT_FIELDS:
            config[field] = text_config[field]
    adjusted = (json.dumps(config, indent=2) + '\n').encode()

    model_view.mkdir()
    for source in checkpoint.iterdir():
        if source.name != 'config.json' and (engram_hash_state is None or source.name != sidecar_name):
            (model_view / source.name).symlink_to(source, target_is_directory=source.is_dir())
    if engram_hash_state is not None:
        (model_view / sidecar_name).symlink_to(engram_hash_state)
    (model_view / 'config.json').write_bytes(adjusted)
    receipt = {
        'field': 'text_config.max_position_embeddings',
        'original_value': original_limit,
        'effective_value': FOUNDRY_CONTEXT_LENGTH,
        'original_config_sha256': original_sha,
        'adjusted_config_sha256': hashlib.sha256(adjusted).hexdigest(),
    }
    if runtime_profile == 'current':
        receipt['dspark_root_fields'] = {field: config[field] for field in DSPARK_ROOT_FIELDS}
    if sidecar_sha is not None:
        receipt['engram_hash_state_sha256'] = sidecar_sha
    (model_view.parent / 'context-override.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('model_view', type=Path)
    parser.add_argument('--runtime-profile', choices=('pr2844', 'current', 'pr3011'), default='pr2844')
    parser.add_argument('--engram-hash-state', type=Path)
    args = parser.parse_args()
    prepare(args.checkpoint, args.model_view, runtime_profile=args.runtime_profile,
            engram_hash_state=args.engram_hash_state)
