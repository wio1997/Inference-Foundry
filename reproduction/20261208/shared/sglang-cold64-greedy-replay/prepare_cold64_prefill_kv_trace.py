"""Add a read-only snapshot at the final 64K prefill's draft KV write."""


STORE = "        self.store_commit_kv(kvs=kvs, swa_loc=swa_loc, positions=positions, pool=pool)\n"
NEXT = "    def project_commit_kv(\n"
TRACE = '''
    def _task18_trace_prefill_kv(self, main_hidden, kvs, swa_loc, positions, pool):
        if get_is_capture_mode() or positions.numel() < 128:
            return
        if int(positions[-1].item()) != 65535:
            return
        if pool.uniform_fp8 or is_unified_kv_triton():
            raise RuntimeError("Unexpected draft KV storage for the 64K trace")

        import hashlib
        import json

        def digest(tensor):
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
            return hashlib.sha256(raw.tobytes()).hexdigest()

        position_list = positions[-128:].tolist()
        locations = swa_loc[-128:].tolist()
        if position_list != list(range(65408, 65536)):
            raise RuntimeError("Expected the final 128 logical positions")
        if min(locations) < 0 or len(set(locations)) != 128:
            raise RuntimeError("Expected one committed location per logical position")
        stage_digests = []
        for stage, kv in zip(self.stages, kvs, strict=True):
            layer_id = stage.self_attn.layer_id
            cache = pool.get_swa_raw_buffer(layer_id)
            if cache.dtype != torch.bfloat16 or cache.ndim != 4 or cache.shape[2] != 1:
                raise RuntimeError(
                    f"Expected NPU BF16 PA_ND KV cache, got {cache.dtype} {tuple(cache.shape)}"
                )
            # Match the exact flat slot indexing in DSV4NPUTokenToKVPool.set_swa_buffer.
            flat_cache = cache.flatten(0, 1)
            if max(locations) >= flat_cache.shape[0]:
                raise RuntimeError("Committed draft KV location exceeds the PA_ND view")
            stored = flat_cache.index_select(0, swa_loc[-128:].to(torch.long))
            stage_digests.append({
                "layer": layer_id,
                "physical_page_size": cache.shape[1],
                "projected_kv_sha256": digest(kv[-128:]),
                "stored_bf16_kv_sha256": digest(stored),
            })
        sample = {
            "rank": torch.distributed.get_rank(),
            "positions": [position_list[0], position_list[-1]],
            "committed_rows": len(locations),
            "target_hidden_sha256": digest(main_hidden[-128:]),
            "stages": stage_digests,
            "layout": "bf16_pa_nd",
        }
        print("TASK18_DRAFT_PREFILL_KV " + json.dumps(sample, sort_keys=True), flush=True)

'''


def bind_prefill_kv_trace(source):
    if source.count(STORE) != 1 or source.count(NEXT) != 1:
        raise ValueError("Draft KV injection source changed")
    if "_task18_trace_prefill_kv" in source:
        raise ValueError("Draft KV trace is already present")
    source = source.replace(
        STORE,
        STORE + "        self._task18_trace_prefill_kv(main_hidden, kvs, swa_loc, positions, pool)\n",
    ).replace(NEXT, TRACE + NEXT)
    compile(source, "deepseek_v4_dspark.py", "exec")
    return source
