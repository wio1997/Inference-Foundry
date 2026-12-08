"""Materialize the bounded Prefill overlay for the pinned SGLang A3 runtime."""

import argparse
from hashlib import sha256
from pathlib import Path


BACKEND_SHA256 = "234aeac7eeb5546e53635e694fe98aee82be6892a2f577dff99319a72cd934b2"
HOOK_SHA256 = "3d1970e11d8061e8cdcb04720f7091d85243f484b54f99a1bb33d6b54fea3f9c"
FORWARD_BATCH_SHA256 = "e399f70ba5d500cc76c488782596ae0db9c6b053c901fcaba66696ff596f03ef"


def source(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected retained source: {path.name}")
    return data.decode()


def replace(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected SGLang anchor: {anchor.strip()}")
    return code.replace(anchor, replacement, 1)


def backend_overlay(path):
    code = source(path, BACKEND_SHA256)
    code = replace(code, "import torch\n", "import torch\n\nfrom a3_swa_tail_runtime import A3SwaTailMixin\n")
    code = replace(code, "class A3V41AttentionBackend(PairMixin,DeepseekV4AscendAttnBackend):",
                   "class A3V41AttentionBackend(A3SwaTailMixin, PairMixin, DeepseekV4AscendAttnBackend):")
    code = replace(code, "            self._qli_fallback_seen=set()\n",
                   "            self._qli_fallback_seen=set()\n            self._a3_init_tail(model_runner)\n")
    code = replace(code, "            buf.max_q=max_q\n", """            buf.max_q=max_q
            replay = getattr(fm, 'a3_swa_rebase', None)
            swa_seq = buf.seq if replay is None else replay.sequence_lengths
            max_swa_seq = max_seq if replay is None else replay.max_sequence_length
""")
    code = replace(code, "cu_seqlens_q=buf.cu,seqused_ori_kv=buf.seq,seqused_cmp_kv=seq,",
                   "cu_seqlens_q=buf.cu,seqused_ori_kv=swa_seq,seqused_cmp_kv=seq,")
    code = replace(code, "max_seqlen_ori_kv=max_seq,max_seqlen_cmp_kv=cmp_capacity,",
                   "max_seqlen_ori_kv=max_swa_seq,max_seqlen_cmp_kv=cmp_capacity,")
    code = replace(code, """            buf.qli_query_parallel=prepare_query_parallel(
                bindings,self._v41_cfg,fb,rows=T,graph_mode=self.graph_mode,
                max_query_len=max_q,global_end=max_seq)
""", """            if not self._a3_tail_building:
                buf.qli_query_parallel=prepare_query_parallel(
                    bindings,self._v41_cfg,fb,rows=T,graph_mode=self.graph_mode,
                    max_query_len=max_q,global_end=max_seq)
""")
    code = replace(code, """            buf.smla_query_parallel=prepare_smla_parallel(
                bindings,self,fb,fm,rows=T,max_q=max_q,end=max_seq)
""", """            buf.smla_query_parallel = None
            if not self._a3_tail_building:
                buf.smla_query_parallel=prepare_smla_parallel(
                    bindings,self,fb,fm,rows=T,max_q=max_q,end=max_seq)
""")
    code = replace(code, """        def init_forward_metadata(self,forward_batch):
            super().init_forward_metadata(forward_batch)
            self._v41_attach_metadata(forward_batch)
""", """        def init_forward_metadata(self,forward_batch):
            super().init_forward_metadata(forward_batch)
            self._v41_attach_metadata(forward_batch)
            self._a3_refresh_tail(forward_batch, bindings)
""")
    code = replace(code, """            super().init_forward_metadata_out_graph(forward_batch,in_capture=in_capture)
            self._v41_attach_metadata(forward_batch)
""", """            super().init_forward_metadata_out_graph(forward_batch,in_capture=in_capture)
            self._v41_attach_metadata(forward_batch)
            self.tail_forward_metadata = None
""")
    code = replace(code, """            fm=self.forward_metadata;buf=fm.v41
            raw=forward_batch.out_cache_loc[:positions.shape[0]].to(torch.int64)
""", """            if self._a3_tail_active:
                forward_batch = self._a3_tail_batch
                run_compressor = run_compressor and layer.layer_id != self.tail_source_kv_layer_id
            fm=self.forward_metadata;buf=fm.v41
            raw=forward_batch.out_cache_loc[:positions.shape[0]].to(torch.int64)
""")
    code = replace(code, """            if compress_ratio==0:
                return super().forward""", """            if compress_ratio==0:
                if self._a3_tail_active:
                    return self._a3_tail_swa(bindings, q, k, layer, forward_batch, attn_sink, save_kv_cache)
                return super().forward""")
    code = replace(code, """            sparse_args=dict(ori_kv=self.token_to_kv_pool.get_swa_buffer(layer.layer_id),
""", """            swa_cache = self.token_to_kv_pool.get_swa_buffer(layer.layer_id)
            replay = getattr(fm, 'a3_swa_rebase', None)
            if replay is not None:
                swa_cache = replay.cache(swa_cache)
            swa_seq = buf.seq if replay is None else replay.sequence_lengths
            sparse_args=dict(ori_kv=swa_cache,
""")
    return replace(code, "cu_seqlens_q=buf.cu,seqused_ori_kv=buf.seq,seqused_cmp_kv=meta.seq,",
                   "cu_seqlens_q=buf.cu,seqused_ori_kv=swa_seq,seqused_cmp_kv=meta.seq,")


def argument_overlay(path):
    code = replace(source(path, HOOK_SHA256), "import logging\n", "import logging\nimport os\n")
    anchor = '    incompatible = (\n        (\n            "prefill CP with the prefill CUDA graph",'
    gate = """    a3_replay = (
        get_platform().is_npu
        and os.environ.get("SGLANG_NPU_V41_A3_COMPAT") == "1"
        and cfg.disaggregation_mode == "null"
        and cfg.attn_cp_size == cfg.dcp_size == 1
        and not cfg.enable_prefill_cp
        and not cfg.enable_encoder_swa_bounded_replay
        and not cfg.enable_two_batch_overlap
        and cfg.cuda_graph_config.prefill.backend == Backend.DISABLED
        and cfg.moe_a2a_backend == "ascend_fuseep"
    )
    if cfg.enable_decoder_swa_bounded_replay and get_platform().is_npu and not a3_replay:
        raise ValueError("A3 bounded replay requires eager colocated Prefill with the A3 FuseEP backend")

"""
    code = replace(code, anchor, gate + anchor)
    return replace(code, """            attn_dp_enabled_of(cfg)
            and not (
                cfg.attn_dp_size == cfg.tp_size
""", """            attn_dp_enabled_of(cfg)
            and not a3_replay
            and not (
                cfg.attn_dp_size == cfg.tp_size
""")


def forward_batch_overlay(path):
    code = source(path, FORWARD_BATCH_SHA256)
    original = """            if local_late_rows is not None:
                late_rows = torch.empty(sync_group_size, dtype=torch.int64)
                all_gather_single(
                    late_rows,
                    torch.tensor([local_late_rows], dtype=torch.int64),
                    group=get_parallel().tp_group.cpu_group,
                )
                self.global_late_layer_num_tokens_cpu = late_rows.tolist()
"""
    candidate = """            if local_late_rows is not None:
                parallel = get_parallel()
                if getattr(model_runner.attn_backend, "_a3_tail_enabled", False):
                    from a3_tail_dp_exchange import gather_a3_tail_rows

                    self.global_late_layer_num_tokens_cpu = gather_a3_tail_rows(
                        local_late_rows, sync_group_size, parallel, all_gather_single
                    )
                else:
                    late_rows = torch.empty(sync_group_size, dtype=torch.int64)
                    all_gather_single(
                        late_rows,
                        torch.tensor([local_late_rows], dtype=torch.int64),
                        group=parallel.tp_group.cpu_group,
                    )
                    self.global_late_layer_num_tokens_cpu = late_rows.tolist()
"""
    return replace(code, original, candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("argument_hook", type=Path)
    parser.add_argument("forward_batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    outputs = {"a3_backend_candidate.py": backend_overlay(args.backend),
               "deepseek_v4_hook.py": argument_overlay(args.argument_hook),
               "forward_batch_info.py": forward_batch_overlay(args.forward_batch)}
    for name, code in outputs.items():
        compile(code, name, "exec")
    args.output.mkdir(exist_ok=False)
    for name, code in outputs.items():
        (args.output / name).write_text(code)
