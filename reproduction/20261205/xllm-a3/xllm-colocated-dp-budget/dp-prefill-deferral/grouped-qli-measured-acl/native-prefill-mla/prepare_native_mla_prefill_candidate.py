"""Prepare the optional native MLA path for eager grouped V4.1 prefill."""

import argparse
import ast
import difflib
import hashlib
from pathlib import Path


BASE_SHA256 = "3a568fccae3fe0bf89a12c52221631ebbe9c8d24e3dbaa22d27ea67e53176825"


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a single measured source anchor: {old.strip().splitlines()[0]}")
    return source.replace(old, new, 1)


LAYOUT = '''@dataclass(frozen=True)
class _NativePrefillSwaLayout:
    history_counts: tuple[int, ...]
    page_bases: tuple[int, ...]
    block_table: torch.Tensor
    window_lengths: torch.Tensor
    page_count: int
    max_window_length: int


def _plan_native_prefill_swa(q_lens, kv_lens, window, block_size, device):
    history = tuple(min(kv - query, window - 1) for kv, query in zip(kv_lens, q_lens, strict=True))
    lengths = tuple(past + query for past, query in zip(history, q_lens, strict=True))
    page_counts = [(span + block_size - 1) // block_size for span in lengths]
    width = max(page_counts)
    page_count = 1  # Unused page zero supplies padding in the launch table.
    bases, table = [], []
    for pages in page_counts:
        bases.append(page_count)
        table.append(list(range(page_count, page_count + pages)) + [0] * (width - pages))
        page_count += pages
    return _NativePrefillSwaLayout(
        history, tuple(bases), torch.tensor(table, dtype=torch.int32, device=device),
        torch.tensor(lengths, dtype=torch.int32, device=device), page_count, max(lengths),
    )


def _pack_native_prefill_swa(current, ring, ring_table, q_lens, kv_lens, plan):
    block_size, head_dim = ring.size(1), ring.size(-1)
    packed = ring.new_zeros((plan.page_count, block_size, 1, head_dim))
    ring_rows = ring.view(-1, head_dim)
    destination = packed.view(-1, head_dim)
    kv = current.view(-1, head_dim)
    offset = 0
    for seq, (q_len, kv_len, past, first_page) in enumerate(zip(q_lens, kv_lens, plan.history_counts,
                                                               plan.page_bases, strict=True)):
        first_row = first_page * block_size
        if past:
            end = kv_len - q_len
            positions = torch.arange(end - past, end, dtype=torch.int64, device=ring.device)
            slots = _cache_slots(ring_table, seq, positions, block_size)
            destination[first_row:first_row + past].copy_(ring_rows.index_select(0, slots))
        start = first_row + past
        destination[start:start + q_len].copy_(kv[offset:offset + q_len])
        offset += q_len
    return packed


'''


NATIVE = '''    def _native_compressed_prefill(self, q, kv, dsa, q_lens, shared, swa_cache, swa_table, sinks):
        kv_lens = dsa._v41_prefill_kv_lens
        if (len(kv_lens) != len(q_lens) or sum(q_lens) != q.size(0) or kv.numel() != q.size(0) * q.size(2)
                or any(not 0 < nq <= nk for nq, nk in zip(q_lens, kv_lens, strict=True))):
            raise ValueError("Native V4.1 prefill requires matching nonempty host query and KV lengths")
        ratio = shared.compress_ratio
        ops = self._prepare_v41_native_indexer()
        if not self._v41_native_mla_ready:
            ops.prepare_ascendc_v41_mla()
            self._v41_native_mla_ready = True
        block_size = swa_cache.size(1)
        plan = shared.native_prefill_swa.get(block_size)
        if plan is None:
            plan = _plan_native_prefill_swa(q_lens, kv_lens, self.sliding_window, block_size, q.device)
            shared.native_prefill_swa[block_size] = plan
        # Keep history and current KV together in scratch. The caller writes
        # back the real ring only after the earliest query has read its window.
        sliding = _pack_native_prefill_swa(kv, swa_cache, swa_table, q_lens, kv_lens, plan)
        committed, residual, _ = shared.native_indexer_metadata[ratio]
        selected = shared.native_compressed_topk
        compressed = shared.key_cache.view(-1, shared.key_cache.size(1), 1, q.size(2))
        metadata_key = ratio, block_size
        tiling = shared.native_prefill_mla_metadata.get(metadata_key)
        if tiling is None:
            tiling = ops.sparse_flash_mla_metadata(
                dsa.actual_seq_lengths_query, plan.window_lengths, committed, residual,
                q.size(1), q.size(2), max(q_lens), plan.max_window_length,
                max(kv_lens) // ratio, selected.size(-1), ratio, self.sliding_window,
            )
            shared.native_prefill_mla_metadata[metadata_key] = tiling
        return ops.sparse_flash_mla(
            q, sliding, plan.block_table, dsa.actual_seq_lengths_query, plan.window_lengths,
            compressed, shared.key_block_table, selected, committed, residual, sinks, tiling,
            q.size(2) ** -0.5, ratio, self.sliding_window,
        )

'''


def edit(old):
    source = replace(old, 'from dataclasses import dataclass\n', 'from dataclasses import dataclass, field\n')
    source = replace(source, 'def _cache_slots(\n', LAYOUT + 'def _cache_slots(\n')
    source = replace(source, '    native_candidate_blocks: torch.Tensor | None = None\n',
                     '    native_candidate_blocks: torch.Tensor | None = None\n'
                     '    native_compressed_topk: torch.Tensor | None = None\n'
                     '    native_prefill_swa: dict[int, _NativePrefillSwaLayout] = field(default_factory=dict)\n'
                     '    native_prefill_mla_metadata: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)\n')
    source = replace(source, '        self._v41_native_indexer = None\n', '        self._v41_native_indexer = None\n'
                     '        self._v41_native_mla_ready = False\n'
                     '        self._v41_native_mla_prefill = os.environ.get("XLLM_V41_NATIVE_MLA_PREFILL") == "1"\n')
    source = replace(source, '        dsa = super()._build_dsa_metadata_for_forward(metadata)\n',
                     '''        dsa = super()._build_dsa_metadata_for_forward(metadata)
        if self._v41_native_mla_prefill and not dsa.is_acl_graph and not bool(getattr(metadata, "is_dummy", False)):
            lengths = getattr(metadata, "kv_seq_lens_host", None)
            if lengths is not None and lengths.device.type == "cpu" and lengths.numel():
                dsa._v41_prefill_kv_lens = tuple(lengths.tolist())
            else:
                dsa._v41_prefill_kv_lens = tuple(getattr(metadata, "kv_seq_lens_host_values", None) or ())
''')
    source = replace(source, '        # The reference attention addresses [SWA ring; query chunk; compressed KV].\n',
                     '        shared.native_compressed_topk = selected\n'
                     '        # The reference attention addresses [SWA ring; query chunk; compressed KV].\n')
    source = replace(source, '    def _csa2_attention(\n', NATIVE + '    def _csa2_attention(\n')
    return replace(source, '        capacity = 0\n        if q_lens and ratio > 0 and topk is not None and shared.key_cache is not None:',
                   '''        host_kv = getattr(dsa, "_v41_prefill_kv_lens", ())
        if (
            self._v41_native_mla_prefill and not dsa.is_acl_graph and host_kv and q_lens
            and max(q_lens) >= 32 and max(host_kv) - max(q_lens) >= 32768
            and ratio in (1, 2) and ratio == shared.compress_ratio and topk is not None
            and shared.native_compressed_topk is not None and sinks is not None
            and layer_cache.swa is not None and swa_bt is not None and swa_bt.numel() > 0
            and shared.key_cache is not None and shared.key_block_table is not None
            and shared.key_cache.dtype == layer_cache.swa.dtype == torch.bfloat16
            and q.device.type == "npu" and q.dtype == kv.dtype == torch.bfloat16 and tuple(q.shape[1:]) == (16, 512)
        ):
            return self._native_compressed_prefill(q, kv, dsa, q_lens, shared, layer_cache.swa, swa_bt, sinks)

        capacity = 0
        if q_lens and ratio > 0 and topk is not None and shared.key_cache is not None:''')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("attention", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.attention.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Expected the measured-ACL grouped QLI candidate with witnesses")
    before = raw.decode()
    after = edit(before)
    ast.parse(after, filename=str(args.attention))
    path = "xllm/python/attention/csa2_attention.py"
    with args.output.open("x") as result:
        result.writelines(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                              "a/" + path, "b/" + path))
