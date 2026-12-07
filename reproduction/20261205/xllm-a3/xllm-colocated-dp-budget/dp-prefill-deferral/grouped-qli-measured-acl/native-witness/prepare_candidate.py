"""Port the verified V4.1 grouped INT8 index layout and V2 indexer, keeping auto unchanged."""

import argparse
import ast
import difflib
from pathlib import Path


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one source hunk: {before.splitlines()[0]}")
    return source.replace(before, after, 1)


def edit_worker(source):
    return replace_once(
        source,
        """  const bool enable_indexer_cache_quant =
      options_.indexer_cache_dtype() == "int8";
  if (enable_lighting_indexer) {
    CHECK_EQ(kv_cache_shape.has_index_cache_scale_shape(),
             enable_indexer_cache_quant)""",
        """  // The V4.1 DSpark draft owns only SWA, with no compressed index rows.
  const bool enable_indexer_cache_quant =
      options_.indexer_cache_dtype() == "int8" &&
      args.model_type() != kDeepseekV41DSparkModelType;
  // V4.1 groups carry pool counts here; their source-layer scales are
  // allocated alongside C1/C2 indices, independently of the flat shape.
  const bool grouped_v41 = kv_cache_shape.has_grouped_cache_layout() &&
                          args.model_type() == "deepseek_v41";
  if (enable_lighting_indexer && !grouped_v41) {
    CHECK_EQ(kv_cache_shape.has_index_cache_scale_shape(),
             enable_indexer_cache_quant)""",
    )


def edit_options(source):
    return replace_once(
        source,
        """      CHECK_EQ(KVCacheConfig::get_instance().indexer_cache_dtype(), "auto")
          << "DeepSeek-V4.1 grouped C1/C2 stores index rows in model dtype.";""",
        """      const auto& index_dtype = KVCacheConfig::get_instance().indexer_cache_dtype();
      const char* native_indexer = std::getenv("XLLM_V41_NATIVE_ATTENTION_BINDING");
      const bool grouped_int8 = use_acl && index_dtype == "int8" && native_indexer && *native_indexer;
      CHECK(index_dtype == "auto" || grouped_int8)
          << "Grouped INT8 requires the V4.1 ACL trial and its native indexer binding.";""",
    )


def edit_storage(source):
    return replace_once(
        source,
        """      tensors.index_cache = allocate_tensor(
          KVCacheTensorRole::INDEX,
          dsv4_block_shape(
              compressed_count, block_size, index_n_heads, index_head_dim),
          create_options.dtype());""",
        """      const bool quantized_indexer =
          create_options.enable_indexer_cache_quant();
      tensors.index_cache = allocate_tensor(
          KVCacheTensorRole::INDEX,
          dsv4_block_shape(
              compressed_count, block_size, index_n_heads, index_head_dim),
          quantized_indexer ? torch::kInt8 : create_options.dtype());
      if (quantized_indexer) {
        tensors.indexer_cache_scale =
            allocate_tensor(KVCacheTensorRole::INDEX_SCALE,
                            {compressed_count, block_size, index_n_heads},
                            torch::kFloat16);
      }""",
    )


def edit_estimator(source):
    return replace_once(
        source,
        """    const int64_t bytes_per_token_block =
        block_size * (head_dim + index_head_dim) * dtype_size;""",
        """    const bool quantized_indexer = model_args.model_type() == "deepseek_v41" &&
                                   options.indexer_cache_dtype == "int8";
    const int64_t bytes_per_index_row =
        quantized_indexer ? index_head_dim * torch::elementSize(torch::kInt8) +
                                torch::elementSize(torch::kFloat16)
                          : index_head_dim * dtype_size;
    const int64_t bytes_per_token_block =
        block_size * (head_dim * dtype_size + bytes_per_index_row);""",
    )


NATIVE_INDEXER = """    def _prepare_v41_native_indexer(self):
        if self._v41_native_indexer is None:
            ops = torch.ops.xllm_kernel
            if not hasattr(ops, "prepare_ascendc_v41_indexer"):
                library = os.environ.get("XLLM_V41_NATIVE_ATTENTION_BINDING")
                if library is None:
                    raise RuntimeError("V4.1 grouped INT8 requires the native QLI V2 binding")
                torch.ops.load_library(library)
            ops.prepare_ascendc_v41_indexer()
            self._v41_native_indexer = ops
        return self._v41_native_indexer

    def _run_native_indexer(self, layer_id, q_idx, weights, dsa, q_lens, shared):
        ops = self._prepare_v41_native_indexer()
        ratio = shared.compress_ratio
        query_offsets = dsa.actual_seq_lengths_query
        max_query_len = max(q_lens)
        key, key_scale = shared.index_cache, shared.index_scale
        block_table = shared.index_block_table
        if shared.native_indexer_metadata is None:
            shared.native_indexer_metadata = {}
        metadata = shared.native_indexer_metadata.get(ratio)
        if metadata is None:
            committed = torch.div(dsa.seq_lens, ratio, rounding_mode="floor")
            residual = dsa.seq_lens.remainder(ratio) if ratio != 1 else None
            tiling = ops.quant_lightning_indexer_v2_metadata(
                query_offsets, committed, residual, self.index_n_heads, self.index_head_dim,
                self.index_topk, max_query_len, block_table.size(1) * key.size(1), ratio,
            )
            metadata = committed, residual, tiling
            shared.native_indexer_metadata[ratio] = metadata
        committed, residual, tiling = metadata
        # Keep the FP16 rounding of the A3 per-head scale before quantizing Q.
        query_fp32 = q_idx.float()
        scale = (query_fp32.abs().amax(dim=-1) / 127).half().clamp_min(2.0**-24)
        query_codes = (query_fp32 / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        is_source = layer_id == self.candidate_source_layer_id
        is_consumer = 0 <= self.candidate_source_layer_id < layer_id
        mode = 1 if is_source else 2 if is_consumer else 3
        if is_consumer and shared.native_candidate_blocks is None:
            raise RuntimeError("V4.1 native reindexing requires the source layer's candidate blocks")
        selected, candidate_blocks = ops.quant_lightning_indexer_v2(
            query_codes, key, weights.half(), scale, key_scale, query_offsets,
            committed, residual, block_table, tiling,
            shared.native_candidate_blocks if is_consumer else None,
            self.index_topk, max_query_len, ratio, mode,
            self.candidate_topk_blocks, self.candidate_block_size,
        )
        witness = self._v41_native_qli_witness
        if witness is not None and ratio not in witness:
            logger.info(
                f"DeepSeek-V4.1 native QLI V2 submitted: ratio={ratio} rows={query_codes.size(0)} "
                f"index_dtype={key.dtype} scale_dtype={key_scale.dtype} "
                f"mode={mode} candidate_block_size={self.candidate_block_size}"
            )
            witness.add(ratio)
        if is_source:
            shared.native_candidate_blocks = candidate_blocks
        # The reference attention addresses [SWA ring; query chunk; compressed KV].
        if max_query_len == 1:
            return torch.where(selected >= 0, selected + self.sliding_window + 1, -1)
        picks = [
            torch.where(indices >= 0, indices + self.sliding_window + q_len, -1)
            for indices, q_len in zip(selected.squeeze(1).split(q_lens), q_lens, strict=True)
        ]
        return torch.nn.utils.rnn.pad_sequence(picks, batch_first=True, padding_value=-1)

"""


def edit_python(source):
    source = replace_once(
        source,
        "    candidates: list[torch.Tensor | None] | None = None\n",
        "    candidates: list[torch.Tensor | None] | None = None\n"
        "    index_scale: torch.Tensor | None = None\n"
        "    native_indexer_metadata: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None = None\n"
        "    native_candidate_blocks: torch.Tensor | None = None\n",
    )
    source = replace_once(
        source,
        "        self.candidate_source_layer_id = int(candidate_source_layer_id)\n",
        "        self._v41_native_indexer = None\n"
        "        self._v41_native_qli_witness = (\n"
        "            set() if os.environ.get(\"XLLM_V41_NATIVE_QLI_WITNESS\") == \"1\" else None\n"
        "        )\n"
        "        self.candidate_source_layer_id = int(candidate_source_layer_id)\n",
    )
    source = replace_once(
        source,
        """                index_k = fp4_act_qdq_e8m0(index_k, 32)
                if layer_cache.index is not None:
                    index_slots = _token_cache_slots(""",
        """                index_scale = None
                if layer_cache.indexer_scale is not None:
                    if layer_cache.index is None or layer_cache.index.dtype != torch.int8:
                        raise RuntimeError("V4.1 grouped scales require an INT8 index cache")
                    from xllm.python import kernels

                    self._prepare_v41_native_indexer()
                    index_k, scale = kernels.dynamic_quant(index_k.bfloat16())
                    index_scale = scale.half().unsqueeze(-1)
                else:
                    index_k = fp4_act_qdq_e8m0(index_k, 32)
                if layer_cache.index is not None:
                    index_slots = _token_cache_slots(""",
    )
    source = replace_once(
        source,
        "                    _scatter_by_slot(layer_cache.index, index_slots, index_k)\n",
        "                    _scatter_by_slot(layer_cache.index, index_slots, index_k)\n"
        "                    if index_scale is not None:\n"
        "                        _scatter_by_slot(layer_cache.indexer_scale, index_slots, index_scale)\n",
    )
    source = replace_once(
        source,
        "        shared.index_cache = layer_cache.index\n",
        "        shared.index_cache = layer_cache.index\n"
        "        shared.index_scale = layer_cache.indexer_scale\n",
    )
    source = replace_once(source, "    def _run_indexer(\n", NATIVE_INDEXER + "    def _run_indexer(\n")
    return replace_once(
        source,
        """        capacity = self._committed_capacity(dsa, ratio, ctx_lens)

        q_idx = layer.indexer_query(ctx.qr)
        q_idx = apply_interleaved_rope(q_idx, ctx.positions, ctx.cos_sin_cache)
        q_idx = fp4_act_qdq_e8m0(q_idx, 32)
        weights = layer.indexer_weights(ctx.x)""",
        """        capacity = self._committed_capacity(dsa, ratio, ctx_lens) if shared.index_scale is None else 0

        q_idx = layer.indexer_query(ctx.qr)
        q_idx = apply_interleaved_rope(q_idx, ctx.positions, ctx.cos_sin_cache)
        if shared.index_scale is not None:
            if dsa is None:
                raise RuntimeError("V4.1 grouped INT8 needs the active DSA lengths")
            if not q_lens:
                shared.topk_idxs = None
                return None
            weights = layer.indexer_weights(ctx.x)
            shared.topk_idxs = self._run_native_indexer(layer_id, q_idx, weights, dsa, q_lens, shared)
            return shared.topk_idxs
        q_idx = fp4_act_qdq_e8m0(q_idx, 32)
        weights = layer.indexer_weights(ctx.x)""",
    )


def prepare(source, measured_attention, output):
    paths = {
        "xllm/core/common/options.cpp": edit_options,
        "xllm/core/runtime/worker_impl.cpp": edit_worker,
        "xllm/core/kv_cache/storage/deepseek_v4_kv_cache_impl.cpp": edit_storage,
        "xllm/core/kv_cache/layout/kv_cache_estimation.cpp": edit_estimator,
        "xllm/python/attention/csa2_attention.py": edit_python,
    }
    sections = []
    for name, edit in paths.items():
        path = measured_attention if name.endswith(".py") else source / name
        before = path.read_text()
        after = edit(before)
        if name.endswith(".py"):
            ast.parse(after, filename=name)
        sections.extend(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                             "a/" + name, "b/" + name))
    with output.open("x") as patch:
        patch.write("".join(sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "measured_attention", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.measured_attention, args.output)
