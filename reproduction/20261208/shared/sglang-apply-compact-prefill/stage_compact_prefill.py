"""Prepare compact WO_A return on the pinned local-query SGLang candidate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


MODEL = Path("swa-tail-overlay/deepseek_v4.py")
BACKEND = Path("overlay/a3_backend_candidate.py")
SHARD = Path("runtime/continuation_G86_prefill_query_exchange_20261115/candidate/smla_query_parallel.py")
PINS = {
    MODEL: "0722ec029ee2be2f7b7fc35ffcd13265a7b6661c4476d10e7b8d7a243fe14ca0",
    BACKEND: "97a88ceb31b8d7f034bf4cacd7994c0ff55366b6f4d4256bfcd2a0eabf8ce607",
    SHARD: "de80fd88ea58cf9d80bff58587c39a675baf9a0907ea150ba9afc48ec685e3f0",
}
FLAG = "SGLANG_TASK18_COMPACT_WO_A=1"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one pinned source anchor: {old[:100]!r}")
    return text.replace(old, new, 1)


def model_code(source):
    init = "        self._prefill_q_lora_replicated = None\n"
    source = once(source, init, init + """        self._prefill_compact_wo_a = False
""")
    vote = "            dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=group)\n"
    source = once(source, vote + "            self._prefill_q_lora_replicated = not bool(differs.item())\n",
                  """            if os.environ.get('SGLANG_TASK18_COMPACT_WO_A') == '1':
                # A peer cannot choose a different return collective on its own.
                unsupported = differs.new_tensor(not self._supports_compact_wo_a())
                votes = torch.stack((differs, unsupported))
                dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=group)
                different_query, unsupported_wo_a = votes.tolist()
                self._prefill_q_lora_replicated = not bool(different_query)
                self._prefill_compact_wo_a = self._prefill_q_lora_replicated and not bool(unsupported_wo_a)
                logger.info('TASK18_COMPACT_WO_A_GATE rank=%d layer=%d enabled=%s',
                            parallel.tp_rank, self.layer_id, self._prefill_compact_wo_a)
            else:
                dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=group)
                self._prefill_q_lora_replicated = not bool(differs.item())
""")
    prep = "    def _forward_prepare(\n"
    source = once(source, prep, """    def _supports_compact_wo_a(self):
        weight = getattr(self.wo_a, 'weight', None)
        return (
            self.is_dsv41 and not self.wo_a_fp8 and not self.use_npu_arch35_mxfp8_wo_a
            and not self.use_fused_wo_a and not self.use_flashinfer_mxfp8_wo_b
            and (self.n_groups, self.n_local_groups, self.o_lora_rank, self.qk_nope_head_dim)
                == (8, 2, 1024, 448)
            and weight is not None and weight.dtype == torch.bfloat16
            and tuple(weight.shape) == (2048, 4096) and weight.is_contiguous()
            and torch_npu.get_npu_format(weight) in (0, 2)
        )

    def _compact_wo_a_inverse_rope(self, values, rows, *, forward_batch, positions):
        cos, sin = self._get_npu_rope_position_cache(
            forward_batch, positions, values.dtype, inverse=True
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            values, None, cos[rows], sin[rows], qk_nope_dim=self.qk_nope_head_dim,
        )

""" + prep)
    local = "                        g48_kwargs['g48_local_query'] = True\n"
    source = once(source, local, local + """                        if self._prefill_compact_wo_a:
                            inverse_rope = functools.partial(
                                self._compact_wo_a_inverse_rope,
                                forward_batch=forward_batch,
                                positions=positions,
                            )
                            g48_kwargs['g48_compact_wo_a'] = (self.wo_a.weight, inverse_rope)
""")
    separate = """                    **g48_kwargs,
                )
            o = o[:, tp_slice, :]
"""
    return once(source, separate, """                    **g48_kwargs,
                )
                if 'g48_compact_wo_a' in g48_kwargs:
                    hits = self._prefill_local_query_hits
                    if hits == 1 or hits % 16 == 0:
                        logger.info('TASK18_COMPACT_WO_A_HIT rank=%d layer=%d hits=%d rows=2048',
                                    get_parallel().tp_rank, self.layer_id, hits)
                    return self._project_wo_b(o, defer_all_reduce)
            o = o[:, tp_slice, :]
""")


def backend_code(source):
    source = once(source, "g48_local_query=False):\n", "g48_local_query=False,g48_compact_wo_a=None):\n")
    call = "            out=run_smla_parallel(bindings,g48_context,q,g48_full_attn_sink,sparse_args,local_query=g48_local_query)\n"
    return once(source, call, """            if g48_compact_wo_a is not None and (
                    not g48_local_query or validating
                    or (self._g48_shadow is not None and not self._g48_shadow.disabled)):
                raise RuntimeError('Compact WO_A requires the validated local query path')
            out=run_smla_parallel(bindings,g48_context,q,g48_full_attn_sink,sparse_args,
                                  local_query=g48_local_query, compact_wo_a=g48_compact_wo_a)
""")


def shard_code(source):
    flag = "ENABLED = os.environ.get('SGLANG_NPU_SMLA_QUERY_ROW_SHARD', '0') == '1'\n"
    source = once(source, flag, flag + "COMPACT_ENABLED = os.environ.get('SGLANG_TASK18_COMPACT_WO_A') == '1'\n")
    source = once(source, '    """One backend-owned 384MiB scratch, reused on one execution stream.\n\n'
                  '    Output is freshly allocated 128MiB, never a scratch alias. Native kernel\n'
                  '    output adds another128MiB transient. No per-layer/slot cache is retained.\n',
                  '    """Backend-owned scratch reused on one execution stream.\n\n'
                  '    Return output is owned by its caller. Compact mode lazily allocates\n'
                  '    scratch for each path reached and retains no per-layer cache.\n')
    scratch = """        self.qrecv = torch.empty((4, 2048, 16, 512), device=device, dtype=torch.bfloat16)
        self.qwide = torch.empty((2048, 64, 512), device=device, dtype=torch.bfloat16)
        self.ysend = torch.empty_like(self.qrecv)
        self.bytes = sum(t.numel() * t.element_size() for t in (self.qrecv, self.qwide, self.ysend))
"""
    source = once(source, scratch, """        self.device = device
        self.qrecv = None
        self.qwide = None
        self.return_buffer = None
        if not COMPACT_ENABLED:
            self.full_input()
            self.return_storage(8192 * 16 * 512)

""".rstrip() + "\n")
    acquire = "    def acquire(self, q):\n"
    source = once(source, acquire, """    def full_input(self):
        import torch
        if self.qrecv is None:
            self.qrecv = torch.empty((4, 2048, 16, 512), device=self.device, dtype=torch.bfloat16)
            self.qwide = self.qrecv.new_empty((2048, 64, 512))

    def return_storage(self, elements):
        import torch
        if self.return_buffer is None or self.return_buffer.numel() < elements:
            if self.return_buffer is not None:
                self.return_buffer.record_stream(self.stream)
            self.return_buffer = torch.empty((elements,), device=self.device, dtype=torch.bfloat16)
        return self.return_buffer[:elements]

    @property
    def bytes(self):
        buffers = (self.qrecv, self.qwide, self.return_buffer)
        return sum(t.numel() * t.element_size() for t in buffers if t is not None)

    def compact_return(self, wide, local_weight, inverse_rope, *, rank, group):
        import torch
        import torch.distributed as dist
        weight_elements = 8 * 1024 * 4096
        storage = self.return_storage(weight_elements + 4 * 2048 * 2 * 1024)
        weights = storage[:weight_elements].view(8, 1024, 4096)
        sender = storage[weight_elements:].view(4, 2048, 2, 1024)
        dist.all_gather_into_tensor(weights, local_weight.view(2, 1024, 4096), group=group)
        first = rank * 2048
        inverse_rope(wide, slice(first, first + 2048))
        groups = wide.view(2048, 8, 4096)
        for peer in range(4):
            band = slice(2 * peer, 2 * peer + 2)
            # Preserve the original two-group BF16 contraction.
            projected = torch.einsum('tgd,grd->tgr', groups[:, band], weights[band])
            sender[peer].copy_(projected)
        restored = wide.new_empty((8192, 2, 1024))
        dist.all_to_all_single(restored, sender.view_as(restored), group=group)
        return restored

""" + acquire)
    source = once(source, "q.device != self.qwide.device", "q.device != self.device")
    source = once(source, "def run(bindings, context, q, full_sink, args, *, local_query=False):\n"
                  '    """Return restored owned [8192,16,512], or None for original path."""\n',
                  "def run(bindings, context, q, full_sink, args, *, local_query=False, compact_wo_a=None):\n"
                  '    """Return owned attention or compact WO_A output according to the validated path."""\n')
    source = once(source, "        if not local_query:\n            dist.all_to_all_single(",
                  "        if not local_query:\n            ws.full_input()\n            dist.all_to_all_single(")
    sparse = "        wide, _ = bindings.sparse(q if local_query else ws.qwide, **call)\n"
    source = once(source, sparse, sparse + """        if compact_wo_a is not None:
            weight, inverse_rope = compact_wo_a
            return ws.compact_return(wide, weight, inverse_rope, rank=context['rank'], group=context['group'])
""")
    old_return = """        ws.ysend.copy_(wide.reshape(2048, 4, 16, 512).permute(1, 0, 2, 3))
        restored = torch.empty_like(ws.qrecv.view(8192, 16, 512))
        dist.all_to_all_single(restored, ws.ysend.view(8192, 16, 512), group=context['group'])
"""
    return once(source, old_return, """        sender = ws.return_storage(8192 * 16 * 512).view(4, 2048, 16, 512)
        sender.copy_(wide.reshape(2048, 4, 16, 512).permute(1, 0, 2, 3))
        restored = wide.new_empty((8192, 16, 512))
        dist.all_to_all_single(restored, sender.view_as(restored), group=context['group'])
""")


def render(source_root):
    result = {}
    for path, transform in ((MODEL, model_code), (BACKEND, backend_code), (SHARD, shard_code)):
        data = (source_root / path).read_bytes()
        if sha256(data).hexdigest() != PINS[path]:
            raise ValueError(f"Pinned source contents changed at {path}")
        result[path] = transform(data.decode())
        compile(result[path], path.as_posix(), "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    changes = {}
    for path, text in render(args.source_root).items():
        dst = args.output / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
        changes[path.as_posix()] = {"before_sha256": PINS[path], "after_sha256": sha256(dst.read_bytes()).hexdigest()}
    print(json.dumps({"flag": FLAG, "sources": changes}, indent=2))
