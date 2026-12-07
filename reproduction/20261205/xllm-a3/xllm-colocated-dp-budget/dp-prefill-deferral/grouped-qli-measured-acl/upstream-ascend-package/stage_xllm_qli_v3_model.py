"""Stage the V3 provider path in the verified xLLM attention source."""

import argparse
from hashlib import sha256
from pathlib import Path


REFERENCE = "779363669b5bbfdc20a8c7d2b1fbcb02876f56b561db3b008b1de3793368c1a1"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one attention source anchor: {old.strip()}")
    return text.replace(old, new, 1)


def integrate(raw):
    if sha256(raw).hexdigest() != REFERENCE:
        raise ValueError("Expected the source from the broadcast-mask model diagnostic")
    text = raw.decode()
    flag = '_ENABLE_SHARED_KV_PREFILL = os.environ.get("XLLM_V41_SHARED_KV_PREFILL") == "1"\n'
    text = replace_once(text, flag, flag + '_ENABLE_NATIVE_QLI_V3 = os.environ.get("XLLM_V41_NATIVE_QLI_V3") == "1"\n')
    state = '    native_candidate_blocks: torch.Tensor | None = None\n'
    text = replace_once(text, state, state + '''    native_candidate_lengths: torch.Tensor | None = None
    native_sparse_indexer_metadata: dict[int, torch.Tensor] | None = None
''')
    text = replace_once(text, '            if not hasattr(ops, "prepare_ascendc_v41_indexer"):\n', '''            symbol = "quant_lightning_indexer_v3" if _ENABLE_NATIVE_QLI_V3 else "prepare_ascendc_v41_indexer"
            if not hasattr(ops, symbol):
''')
    text = replace_once(text, 'raise RuntimeError("V4.1 grouped INT8 requires the native QLI V2 binding")',
                        'raise RuntimeError("V4.1 grouped INT8 requires the configured native QLI binding")')
    text = replace_once(text, '            tiling = ops.quant_lightning_indexer_v2_metadata(\n', '''            metadata_op = (ops.quant_lightning_indexer_v2_metadata_va if _ENABLE_NATIVE_QLI_V3
                           else ops.quant_lightning_indexer_v2_metadata)
            tiling = metadata_op(
''')
    text = replace_once(text, '''        selected, candidate_blocks = ops.quant_lightning_indexer_v2(
            query_codes, key, weights.half(), scale, key_scale, query_offsets,
            committed, residual, block_table, tiling,
            shared.native_candidate_blocks if is_consumer else None,
            self.index_topk, max_query_len, ratio, mode,
            self.candidate_topk_blocks, self.candidate_block_size,
        )
''', '''        common = (query_codes, key, weights.half(), scale, key_scale, query_offsets,
                  committed, residual, block_table)
        geometry = (self.index_topk, max_query_len, ratio, mode,
                    self.candidate_topk_blocks, self.candidate_block_size)
        blocks = shared.native_candidate_blocks if is_consumer else None
        if _ENABLE_NATIVE_QLI_V3:
            lengths = shared.native_candidate_lengths if is_consumer else None
            if is_consumer:
                if lengths is None:
                    raise RuntimeError("V4.1 QLI V3 consumer requires the producer's device counts")
                if shared.native_sparse_indexer_metadata is None:
                    shared.native_sparse_indexer_metadata = {}
                sparse = shared.native_sparse_indexer_metadata
                if ratio not in sparse:
                    sparse[ratio] = ops.quant_sparse_lightning_indexer_metadata(
                        query_offsets, committed, residual, lengths, self.index_n_heads, self.index_head_dim,
                        self.index_topk, max_query_len, block_table.size(1) * key.size(1), ratio,
                    )
                tiling = sparse[ratio]
            selected, candidate_blocks, candidate_lengths = ops.quant_lightning_indexer_v3(
                *common, tiling, blocks, lengths, *geometry,
            )
            if is_source:
                shared.native_candidate_lengths = candidate_lengths
                shared.native_sparse_indexer_metadata = None
        else:
            selected, candidate_blocks = ops.quant_lightning_indexer_v2(*common, tiling, blocks, *geometry)
''')
    text = replace_once(text, '''        if witness is not None and ratio not in witness:
            logger.info(
                f"DeepSeek-V4.1 native QLI V2 submitted: ratio={ratio} rows={query_codes.size(0)} "
''', '''        witness_key = (ratio, mode) if _ENABLE_NATIVE_QLI_V3 else ratio
        if witness is not None and witness_key not in witness:
            version = 3 if _ENABLE_NATIVE_QLI_V3 else 2
            logger.info(
                f"DeepSeek-V4.1 native QLI V{version} submitted: ratio={ratio} rows={query_codes.size(0)} "
''')
    text = replace_once(text, '            witness.add(ratio)\n', '            witness.add(witness_key)\n')
    compile(text, "csa2_attention.py", "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as destination:
        destination.write(integrate(args.original.read_bytes()))
