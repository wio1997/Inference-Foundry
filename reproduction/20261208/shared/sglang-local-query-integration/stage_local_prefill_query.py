"""Stage local query-row WQ_B projection on the admitted SGLang recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess


MODEL = Path("swa-tail-overlay/deepseek_v4.py")
BACKEND = Path("overlay/a3_backend_candidate.py")
SHARD = Path("runtime/continuation_G86_prefill_query_exchange_20261115/candidate/smla_query_parallel.py")
PINS = {
    MODEL: "446a7bde07f90ae27690c023ff83d3d1cfe897b73fb7a2d463dcbb6b9eb38c63",
    BACKEND: "c5f1f7d9c1933db385be0a74e3d68b9dbf261e948c05d411694aecdaa044075a",
    SHARD: "07d945ac42be487dce47ccff0ec19ccc5c8980b88c3bfcd3de9660907a7f2d37",
}
FLAG = "SGLANG_TASK18_LOCAL_PREFILL_QUERY=1"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"

REPLICA = '''        # Only the target eager query-sharded prefill path owns a full WQ_B.
        # Decode, SWA replay and the draft keep their original local projection.
        self.prefill_wq_b = None
        if (
            _is_npu and self.is_dsv41
            and os.environ.get('SGLANG_TASK18_LOCAL_PREFILL_QUERY') == '1'
            and 0 <= layer_id < 20 and self.compress_ratio in (1, 2)
            and (self.attn_tp_size, self.n_heads, self.n_local_heads) == (4, 64, 16)
            and (self.q_lora_rank, self.head_dim) == (1280, 512)
            and quant_config is not None and quant_config.get_name() == 'modelslim'
        ):
            self.prefill_wq_b = ReplicatedLinear(
                self.q_lora_rank, self.n_heads * self.head_dim,
                bias=False, quant_config=quant_config, prefix=add_prefix('wq_b', prefix),
            )
        self._prefill_q_lora_replicated = None
        self._prefill_local_query_hits = 0

'''

MODEL_HELPER = '''    def _local_prefill_query_rows(self, backend, batch, q_lora, q_out):
        if (self.prefill_wq_b is None or q_out is not None or self.use_mega_attention
                or get_attn_tp_context().input_scattered):
            return None
        get_rows = getattr(backend, 'local_prefill_query_slice', None)
        if get_rows is None:
            return None
        rows = get_rows(batch, self.compress_ratio)
        if rows is None:
            return None
        if self._prefill_q_lora_replicated is None:
            import torch.distributed as dist
            parallel = get_parallel()
            group = parallel.attn_tp_group.device_group
            assert tuple(q_lora.shape) == (8192, 1280) and q_lora.dtype == torch.bfloat16
            # All peers agree on this one-time real-model check before any
            # rank can omit the first all-to-all. Compare BF16 storage bits.
            contiguous = q_lora.contiguous()
            reference = contiguous.clone()
            dist.broadcast(reference, dist.get_global_rank(group, 0), group=group)
            differs = torch.ne(reference.view(torch.int16), contiguous.view(torch.int16)).any().to(torch.int32)
            dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=group)
            self._prefill_q_lora_replicated = not bool(differs.item())
            logger.info('TASK18_LOCAL_QUERY_REPLICA rank=%d layer=%d equal=%s',
                        parallel.tp_rank, self.layer_id, self._prefill_q_lora_replicated)
        if not self._prefill_q_lora_replicated:
            return None
        self._prefill_local_query_hits += 1
        if self._prefill_local_query_hits == 1 or self._prefill_local_query_hits % 16 == 0:
            logger.info('TASK18_LOCAL_QUERY_HIT rank=%d layer=%d hits=%d rows=2048',
                        get_parallel().tp_rank, self.layer_id, self._prefill_local_query_hits)
        return rows

'''

BACKEND_HELPER = '''        def local_prefill_query_slice(self, batch, ratio):
            buf = getattr(self.forward_metadata, 'v41', None)
            context = getattr(buf, 'smla_query_parallel', None)
            if (context is None or context['fb'] is not batch or ratio not in context['plans']
                    or (self._g48_shadow is not None and not self._g48_shadow.disabled)
                    or (self._qli_shadow is not None and self._qli_shadow.active is not None)):
                return None
            start = context['rank'] * 2048
            return slice(start, start + 2048)

'''


def once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Expected one production source anchor {original[:120]!r}")
    return source.replace(original, replacement, 1)


def model_code(source):
    after_init = "            compress_ratio=compress_ratio_override,\n        )\n\n        active_rope_scaling = None\n"
    source = once(source, after_init, after_init.replace("        active_rope_scaling", REPLICA + "        active_rope_scaling"))
    begin = "    def _forward_prepare(\n"
    source = once(source, begin, MODEL_HELPER + begin)
    qkv = """        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
"""
    source = once(source, qkv, """        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            local_rows = self._local_prefill_query_rows(attn_backend, forward_batch, q_lora, q_out)
            if local_rows is None:
                q, _ = self.wq_b(q_lora)
                q = q.view(-1, self.n_local_heads, self.head_dim)
            else:
                q, _ = self.prefill_wq_b(q_lora[local_rows])
                q = q.view(2048, self.n_heads, self.head_dim)
""")
    rotary = """            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                kv.unsqueeze(1),
                cos4,
                sin4,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            kv_for_cache = kv
"""
    source = once(source, rotary, """            if local_rows is None:
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    q, kv.unsqueeze(1), cos4, sin4, qk_nope_dim=self.qk_nope_head_dim,
                )
            else:
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    q, None, cos4[local_rows], sin4[local_rows], qk_nope_dim=self.qk_nope_head_dim,
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    kv.unsqueeze(1), None, cos4, sin4, qk_nope_dim=self.qk_nope_head_dim,
                )
            kv_for_cache = kv
""")
    kwargs = """                    **({"g48_full_attn_sink": self.attn_sink}
                       if (_is_npu and os.environ.get('SGLANG_NPU_SMLA_QUERY_ROW_SHARD', '0') == '1'
                           and getattr(attn_backend, '_v41_enabled', False)
                           and forward_batch.forward_mode.is_extend_without_speculative())
                       else {}),
"""
    source = once(source, kwargs, "                    **g48_kwargs,\n")
    eager = """            else:
                o = attn_backend.forward(
                    q=attn_q,
"""
    source = once(source, eager, """            else:
                g48_kwargs = {}
                if (_is_npu and os.environ.get('SGLANG_NPU_SMLA_QUERY_ROW_SHARD', '0') == '1'
                        and getattr(attn_backend, '_v41_enabled', False)
                        and forward_batch.forward_mode.is_extend_without_speculative()):
                    g48_kwargs['g48_full_attn_sink'] = self.attn_sink
                    if q.shape[0] != x.shape[0]:
                        g48_kwargs['g48_local_query'] = True
                o = attn_backend.forward(
                    q=attn_q,
""")
    loader = """                                param = params_dict[name]

                                weight_loader = auto_weight_loader(param)
"""
    source = once(source, loader, """                                if '.wq_b.' in name:
                                    replica_name = name.replace('.wq_b.', '.prefill_wq_b.', 1)
                                    if replica_name in params_dict:
                                        replica = params_dict[replica_name]
                                        auto_weight_loader(replica)(replica, loaded_weight)
                                        loaded_params.add(replica_name)
""" + loader)
    missing = "        unloaded_params = params_dict.keys() - loaded_params\n"
    return once(source, missing, missing + """        missing_prefill_query = sorted(name for name in unloaded_params if '.prefill_wq_b.' in name)
        if missing_prefill_query:
            raise RuntimeError(f'Checkpoint did not supply the local Prefill query weights: {missing_prefill_query}')
""")


def backend_code(source):
    anchor = "        def forward(self,q,k,v,layer,forward_batch,*,compress_ratio=0,attn_sink=None,save_kv_cache=True,g48_full_attn_sink=None):\n"
    source = once(source, anchor, BACKEND_HELPER + anchor.replace("g48_full_attn_sink=None", "g48_full_attn_sink=None,g48_local_query=False"))
    call = "            out=run_smla_parallel(bindings,g48_context,q,g48_full_attn_sink,sparse_args)\n"
    source = once(source, call, call.replace("sparse_args)", "sparse_args,local_query=g48_local_query)"))
    anchor = "            if out is None:\n                out,_=bindings.sparse(q,**sparse_args)\n"
    return once(source, anchor, """            if out is None:
                if g48_local_query:
                    raise RuntimeError('Local query projection lost its matching sparse plan')
                out,_=bindings.sparse(q,**sparse_args)
""")


def shard_code(source):
    source = once(source, "def run(bindings, context, q, full_sink, args):\n",
                  "def run(bindings, context, q, full_sink, args, *, local_query=False):\n")
    target = "    if (tuple(q.shape) != (8192, 16, 512) or q.dtype != torch.bfloat16\n"
    source = once(source, target, """    expected_query = (2048, 64, 512) if local_query else (8192, 16, 512)
    if (tuple(q.shape) != expected_query or q.dtype != torch.bfloat16
""")
    source = once(source, """        dist.all_to_all_single(ws.qrecv.view(8192, 16, 512), q, group=context['group'])
        ws.qwide.view(2048, 4, 16, 512).copy_(ws.qrecv.permute(1, 0, 2, 3))
        wide, _ = bindings.sparse(ws.qwide, **call)
""", """        if not local_query:
            dist.all_to_all_single(ws.qrecv.view(8192, 16, 512), q, group=context['group'])
            ws.qwide.view(2048, 4, 16, 512).copy_(ws.qrecv.permute(1, 0, 2, 3))
        wide, _ = bindings.sparse(q if local_query else ws.qwide, **call)
""")
    return once(source, "        restored = torch.empty_like(q)\n",
                "        restored = torch.empty_like(ws.qrecv.view(8192, 16, 512))\n")


def render(control):
    changes = {}
    for relative, transform in ((MODEL, model_code), (BACKEND, backend_code), (SHARD, shard_code)):
        data = (control / relative).read_bytes()
        assert sha256(data).hexdigest() == PINS[relative], relative
        result = transform(data.decode())
        compile(result, str(relative), "exec")
        changes[relative] = result
    return changes


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash):
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_formal

    changes = render(control)
    proof = clone_formal(control, candidate, accepted_hash, launch_hash, inputs_hash,
                         build_backend=lambda _: changes[BACKEND],
                         verify_backend=lambda _: {"compiled_actual_source": True},
                         run_label="local-prefill-query")
    changed = []
    for relative in (MODEL, SHARD):
        target = candidate / relative
        assert target.resolve().is_relative_to(candidate.resolve()) and not target.is_symlink()
        if target.is_file():
            assert sha256(target.read_bytes()).hexdigest() == PINS[relative]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(changes[relative])
        changed.append(target)
    launcher = candidate / "launch.sh"
    arguments = shlex.split(launcher.read_text())
    arguments[arguments.index(IMAGE):arguments.index(IMAGE)] = ["-e", FLAG]
    launcher.write_text(shlex.join(arguments) + "\n")
    review = candidate / "launch-review.json"
    record = json.loads(review.read_bytes())
    record["formal_launch_sha256"] = sha256(launcher.read_bytes()).hexdigest()
    review.write_text(json.dumps(record, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (*changed, launcher, review):
        entries[path.relative_to(candidate).as_posix()] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], cwd=candidate, check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": entries["launch.sh"], "feature_flag": FLAG,
            "altered_sources": {str(path): entries[str(path)] for path in changes}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    for key in ("accepted_hash", "launch_hash", "inputs_hash"):
        parser.add_argument(key)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
