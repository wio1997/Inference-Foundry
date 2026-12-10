"""Remove a scheduling dependency between original NPU eager prefill operations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


MODEL_SHA256 = "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe"
ENVIRONMENT = "SGLANG_TASK18_C64_PREFILL_QKV_OVERLAP"
METHOD = "    def _forward_prepare(\n"
NPU_BRANCH = "        elif _is_npu:\n            q_lora = self.q_norm(q_lora)\n"
RESUME = "        else:\n            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)\n"
SOURCES = """        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
"""
ROPE = """        cos4, sin4 = self._get_npu_rope_position_cache(
            forward_batch, positions, q.dtype, inverse=False
        )
"""
HELPER_START = """    def _prepare_npu_q_and_swa(
        self, x, q_lora, qkv_a, positions, forward_batch, attn_backend, q_out, use_cp, rope=None
    ):
"""
BRANCH = """        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            qkv_stream = self._eager_a3_prefill_qkv_stream(
                x, forward_batch, attn_backend, use_cp, unified
            )
            if qkv_stream is None:
                q = self._prepare_npu_q_and_swa(
                    x, q_lora, qkv_a, positions, forward_batch, attn_backend, q_out, use_cp
                )
            else:
                current = torch.npu.current_stream(x.device)
                # Materialize any per-forward RoPE memo on its current-stream
                # owner before either path consumes it.
                rope = self._get_npu_rope_position_cache(
                    forward_batch, positions, x.dtype, inverse=False
                )
                qkv_stream.wait_stream(current)
                try:
                    for tensor in (x, q_lora, qkv_a, positions, q_out, *rope):
                        if tensor is not None:
                            tensor.record_stream(qkv_stream)
                    with torch.npu.stream(qkv_stream):
                        q = self._prepare_npu_q_and_swa(
                            x, q_lora, qkv_a, positions, forward_batch, attn_backend, q_out, use_cp, rope
                        )
                    attn_backend.forward_low_ratio_sources(
                        layer=self,
                        x=x,
                        q_lora=q_lora,
                        positions=positions,
                        forward_batch=forward_batch,
                    )
                finally:
                    current.wait_stream(qkv_stream)
                q.record_stream(current)
                npu_prefill_sources_done = True
                self._note_eager_a3_prefill_qkv_overlap(x.shape[0])
            kv = None
"""
STREAM_HELPER = """    def _eager_a3_prefill_qkv_stream(self, x, forward_batch, attn_backend, use_cp, unified):
        if not _TASK18_C64_PREFILL_QKV_OVERLAP:
            return None
        if (
            self.is_dsv41
            and self.alt_streams is not None
            and len(self.alt_streams) >= 3
            and self.compress_ratio in (1, 2)
            and (self.compressor is not None or self.indexer is not None)
            and forward_batch.forward_mode.name == "EXTEND"
            and x.shape[0] == 8192
            and x.dtype == torch.bfloat16
            and not use_cp
            and not unified
            and not get_is_capture_mode()
            and not _low_ratio_sources_break(attn_backend, forward_batch)
            and not is_in_breakable_cuda_graph()
            and type(attn_backend).__name__ == "A3V41AttentionBackend"
        ):
            return self.alt_streams[2]
        return None

    def _note_eager_a3_prefill_qkv_overlap(self, rows):
        global _TASK18_C64_PREFILL_QKV_OVERLAP_LAYER, _TASK18_C64_PREFILL_QKV_OVERLAP_STEPS
        if _TASK18_C64_PREFILL_QKV_OVERLAP_LAYER is None:
            _TASK18_C64_PREFILL_QKV_OVERLAP_LAYER = self.layer_id
        if self.layer_id != _TASK18_C64_PREFILL_QKV_OVERLAP_LAYER:
            return
        _TASK18_C64_PREFILL_QKV_OVERLAP_STEPS += 1
        if _TASK18_C64_PREFILL_QKV_OVERLAP_STEPS % 16 == 1:
            from time import time_ns

            print(
                f"TASK18_C64_PREFILL_QKV_OVERLAP rank={get_parallel().tp_rank} "
                f"layer={self.layer_id} rows={rows} step={_TASK18_C64_PREFILL_QKV_OVERLAP_STEPS} "
                f"wall_ns={time_ns()}",
                flush=True,
            )

"""


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source anchor: {old[:76]!r}")
    return text.replace(old, new, 1)


def render(source):
    if sha256(source).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the admitted cold 64K model source")
    data = source.decode("utf-8")
    begin = data.index(METHOD)
    end = data.index("    def _forward_real_rows(", begin)
    method = data[begin:end]
    left = method.index(NPU_BRANCH)
    right = method.index(RESUME, left)
    retained = method[left + len(NPU_BRANCH):right]
    retained = "".join(line[4:] if line.strip() else line for line in retained.splitlines(keepends=True))
    retained = once(retained, "        kv = None\n", "")
    retained = once(
        retained, ROPE,
        """        if rope is None:
            rope = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
        else:
            assert rope[0].dtype == q.dtype == rope[1].dtype
        cos4, sin4 = rope
""",
    )
    helper = STREAM_HELPER + HELPER_START + retained + "        return q\n\n"
    method = method[:left] + BRANCH + method[right:]
    method = once(method, "        use_cp = is_cp_active(forward_batch)\n",
                  "        npu_prefill_sources_done = False\n        use_cp = is_cp_active(forward_batch)\n")
    method = once(method, SOURCES, "        if npu_prefill_sources_done:\n            return q, kv\n\n" + SOURCES)
    data = data[:begin] + helper + method + data[end:]
    # Define the switch after imports; this file already imports os.
    assertion = "class DeepseekV4DecoderLayerBase(nn.Module):\n"
    data = once(
        data, assertion,
        f'_TASK18_C64_PREFILL_QKV_OVERLAP = os.environ.get("{ENVIRONMENT}") == "1"\n'
        '_TASK18_C64_PREFILL_QKV_OVERLAP_LAYER = None\n'
        '_TASK18_C64_PREFILL_QKV_OVERLAP_STEPS = 0\n\n\n' + assertion,
    )
    compile(data, "deepseek_v4.py", "exec")
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("candidate",type=Path)
    paths=parser.parse_args()
    text=render(paths.source.read_bytes())
    with paths.candidate.open("x") as output:
        output.write(text)
    print(json.dumps({
        "reference_model_sha256":MODEL_SHA256,
        "candidate_model_sha256":sha256(text.encode()).hexdigest(),
        "switch":ENVIRONMENT,
        "scope":"Same Q/KV, SWA, compressed index operations and numeric path; only stream placement of Q/KV and synchronization differ in full eager BF16 Prefill chunks.",
    },indent=2))
