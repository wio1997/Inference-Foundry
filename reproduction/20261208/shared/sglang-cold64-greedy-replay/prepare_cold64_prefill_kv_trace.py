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
        layout = pool.get_swa_key_layout()
        page_size = pool.get_swa_key_page_size()
        if pool.swa_page_size != page_size:
            raise RuntimeError("Draft KV writer and accessor disagree on the page size")

        page_ids = sorted({loc // page_size for loc in locations})
        page_index = {page: index for index, page in enumerate(page_ids)}
        stage_digests = []
        for stage, kv in zip(self.stages, kvs, strict=True):
            layer_id = stage.self_attn.layer_id
            cache = pool.get_swa_raw_buffer(layer_id)
            if cache.dtype != torch.uint8 or cache.ndim != 2:
                raise RuntimeError("Expected two-dimensional packed draft KV pages")
            if cache.shape[1] < layout.page_bytes(page_size):
                raise RuntimeError("Draft KV pages are shorter than the configured layout")
            pages = cache.index_select(
                0, torch.tensor(page_ids, dtype=torch.long, device=cache.device)
            ).cpu().numpy()
            data = hashlib.sha256()
            scales = hashlib.sha256()
            scale_bytes = 7 if layout.value == "v4" else layout.scale_bytes
            for location in locations:
                page, row = divmod(location, page_size)
                packed = pages[page_index[page]]
                if layout.is_interleaved:
                    data_offset = row * layout.bytes_per_token
                    scale_offset = data_offset + layout.data_bytes
                else:
                    data_offset = row * layout.data_bytes
                    scale_offset = page_size * layout.data_bytes + row * layout.scale_bytes
                data.update(packed[data_offset:data_offset + layout.data_bytes].tobytes())
                scales.update(packed[scale_offset:scale_offset + scale_bytes].tobytes())
            stage_digests.append({
                "layer": layer_id,
                "projected_kv_sha256": digest(kv[-128:]),
                "stored_data_sha256": data.hexdigest(),
                "stored_scales_sha256": scales.hexdigest(),
            })
        sample = {
            "rank": torch.distributed.get_rank(),
            "positions": [position_list[0], position_list[-1]],
            "committed_rows": len(locations),
            "target_hidden_sha256": digest(main_hidden[-128:]),
            "stages": stage_digests,
            "layout": layout.value,
            "page_size": page_size,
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
