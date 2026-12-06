"""Probe native QLI mode 2 over compact logical pages without copying the KV."""

import argparse
import json
import statistics
from dataclasses import dataclass

import torch


PAGE_ROWS = 16
SOURCE_PAGE_ROWS = 128
CANDIDATE_ROWS = 8
GROUP_ROWS = 4
TOPK = 512


@dataclass
class VirtualPages:
    physical: torch.Tensor
    logical: torch.Tensor
    virtual_candidates: torch.Tensor
    used_keys: torch.Tensor
    cu_query: torch.Tensor
    group_capacity: int

    def restore(self, indices):
        flat = indices.reshape(indices.size(0), -1).long()
        groups = torch.arange(self.logical.size(0), device=indices.device).repeat_interleave(GROUP_ROWS)
        page = flat.clamp(min=0).div(PAGE_ROWS, rounding_mode="floor")
        logical_page = self.logical[groups[:, None], page]
        original = logical_page * PAGE_ROWS + flat.remainder(PAGE_ROWS)
        return torch.where(flat >= 0, original, -1).to(indices.dtype).reshape(indices.shape)


def virtual_pages(candidate, block_table, end):
    rows, _, width = candidate.shape
    assert rows % GROUP_ROWS == 0 and candidate.shape[1] == 1
    assert isinstance(end, int) and end >= rows
    pages = (end + PAGE_ROWS - 1) // PAGE_ROWS
    groups = rows // GROUP_ROWS
    device = candidate.device
    group_ends = torch.arange(end - rows + GROUP_ROWS, end + 1, GROUP_ROWS, dtype=torch.int32, device=device)
    query_ends = (group_ends[:, None] + torch.arange(1-GROUP_ROWS, 1, dtype=torch.int32, device=device)).reshape(-1, 1)
    source = candidate[:, 0, :]
    present = (source >= 0) & (source * CANDIDATE_ROWS < query_ends)
    page_id = source.div(PAGE_ROWS // CANDIDATE_ROWS, rounding_mode="floor")
    hits = torch.where(present, page_id, pages).reshape(groups, GROUP_ROWS * width)
    bitmap = torch.zeros((groups, pages + 1), dtype=torch.int8, device=device)
    bitmap.scatter_(1, hits.long(), present.reshape(groups, GROUP_ROWS * width).to(torch.int8))

    # A native bottom-right causal mask uses the four consecutive query
    # coordinates. Keep the terminal pages even when their rows were not proposed.
    terminal = torch.stack(((group_ends - GROUP_ROWS) // PAGE_ROWS, (group_ends - 1) // PAGE_ROWS), dim=1)
    bitmap.scatter_(1, terminal.long(), 1)
    bitmap = bitmap[:, :pages]
    ranks = bitmap.cumsum(dim=-1, dtype=torch.int32)
    ordinals = (ranks - 1).gather(1, page_id.clamp(min=0, max=pages-1).reshape(groups, -1).long())
    mapped = ordinals.reshape(rows, width) * (PAGE_ROWS // CANDIDATE_ROWS) + source.remainder(PAGE_ROWS // CANDIDATE_ROWS)
    virtual_candidates = torch.where(present, mapped, -1).unsqueeze(1).contiguous()

    capacity = min(pages, GROUP_ROWS * width + terminal.size(1))
    ordered = torch.arange(pages, dtype=torch.int32, device=device).expand(groups, pages)
    place = torch.where(bitmap != 0, ranks - 1, capacity)
    values = torch.zeros((groups, capacity + 1), dtype=torch.int32, device=device)
    values.scatter_(1, place.long(), ordered)
    logical = values[:, :capacity].contiguous()

    # Refactor [P,128,1,D] into [P*8,16,1,D] without rearranging storage.
    factor = SOURCE_PAGE_ROWS // PAGE_ROWS
    physical = block_table.reshape(-1)[logical.div(factor, rounding_mode="floor").long()] * factor
    physical = (physical + logical.remainder(factor)).int()
    used_keys = (ranks[:, -1] - 1) * PAGE_ROWS + (group_ends - 1).remainder(PAGE_ROWS) + 1
    cu_query = torch.arange(0, rows+1, GROUP_ROWS, dtype=torch.int32, device=device)
    return VirtualPages(physical, logical, virtual_candidates, used_keys, cu_query, capacity)


def fixture(rows, end, candidate_width):
    generator = torch.Generator().manual_seed(814209)
    pages = (end + SOURCE_PAGE_ROWS - 1) // SOURCE_PAGE_ROWS
    table = torch.randperm(pages, generator=generator).int().reshape(1, -1)
    blocks = (end + CANDIDATE_ROWS - 1) // CANDIDATE_ROWS
    permutation = torch.randperm(blocks, generator=generator)
    shared = candidate_width // 2
    group = torch.arange(rows // GROUP_ROWS)[:, None, None]
    row = torch.arange(GROUP_ROWS)[None, :, None]
    common = torch.arange(shared)[None, None, :].expand(rows // GROUP_ROWS, GROUP_ROWS, shared)
    unique = shared + torch.arange(candidate_width-shared)[None,None,:] + row * (candidate_width-shared)
    source = permutation[(torch.cat((common, unique.expand(rows//GROUP_ROWS,-1,-1)), dim=-1)+group*29) % blocks]
    source = source.reshape(rows, 1, candidate_width).int()
    source[::11, :, :2] = -1
    source[::19, :, 2] = source[::19, :, 3]
    return source, table


def check_cpu():
    rows, end = 20, 16402
    candidate, table = fixture(rows, end, 128)
    state = virtual_pages(candidate, table, end)
    original_end = torch.arange(end-rows+1, end+1)[:, None]
    eligible = (candidate[:, 0, :] >= 0) & (candidate[:, 0, :] * CANDIDATE_ROWS < original_end)
    remapped = state.restore(state.virtual_candidates * CANDIDATE_ROWS)[:, 0, :]
    expected = torch.where(eligible, candidate[:, 0, :] * CANDIDATE_ROWS, -1)
    assert torch.equal(expected, remapped)
    groups = torch.arange(rows // GROUP_ROWS).repeat_interleave(GROUP_ROWS)
    virtual_end = state.used_keys[groups, None] - torch.arange(GROUP_ROWS-1,-1,-1).repeat(rows//GROUP_ROWS)[:, None]
    key_offsets = torch.arange(CANDIDATE_ROWS).reshape(1,1,-1)
    original_vis = candidate[:, 0, :, None] * CANDIDATE_ROWS + key_offsets < original_end[:, :, None]
    new_vis = state.virtual_candidates[:, 0, :, None] * CANDIDATE_ROWS + key_offsets < virtual_end[:, :, None]
    assert torch.equal(original_vis[eligible], new_vis[eligible])
    active = torch.arange(state.group_capacity)[None,:] * PAGE_ROWS < state.used_keys[:,None]
    stored_original = table[0, state.logical//(SOURCE_PAGE_ROWS//PAGE_ROWS)] * SOURCE_PAGE_ROWS
    stored_original += (state.logical % (SOURCE_PAGE_ROWS//PAGE_ROWS)) * PAGE_ROWS
    assert torch.equal(state.physical[active] * PAGE_ROWS, stored_original[active])
    print(json.dumps({"cpu_exact_logical_restore":True, "partial_causal_pages":True, "shuffled_pa_bbnd":True,
                      "rows":rows, "source_end":end, "virtual_keys":state.used_keys.tolist()}), flush=True)


def check_npu(rows, end, width):
    from a3_donor_bindings_g4 import make_bindings
    from prepare_indexer_indices import prepare_indexer_indices
    from sglang_qli_restore_virtual_indices import restore_virtual_indices

    op = make_bindings()
    gen = torch.Generator().manual_seed(660291)
    candidate, table = fixture(rows, end, width)
    candidate, table = candidate.npu(), table.npu()
    page_count = table.size(1)
    q = torch.randint(-32, 33, (rows,32,128), dtype=torch.int8, generator=gen).npu()
    k = torch.randint(-32, 33, (page_count,SOURCE_PAGE_ROWS,1,128), dtype=torch.int8, generator=gen).npu()
    qs = (0.04 + torch.rand((rows,32), generator=gen)*0.01).half().npu()
    weights = (torch.randn((rows,32), generator=gen)*0.04).half().npu()
    ks = (0.04 + torch.rand((page_count,SOURCE_PAGE_ROWS,1), generator=gen)*0.01).half().npu()
    dense_cu = torch.tensor([0, rows], dtype=torch.int32, device=q.device)
    dense_end = torch.tensor([end], dtype=torch.int32, device=q.device)

    def metadata(cu, lengths, max_q, max_k):
        return op.qli_metadata(32, 1, 128, TOPK, 2, cu_seqlens_q=cu, seqused_k=lengths, batch_size=lengths.numel(),
                               max_seqlen_q=max_q,max_seqlen_k=max_k,layout_q="TND",layout_k="PA_BBND",mask_mode=3,cmp_ratio=1)

    def score(keys,key_scales,blocks,candidates,cu,lengths,max_q,meta):
        return op.qli(q,keys,weights,qs,key_scales,TOPK,2,block_table=blocks,metadata=meta,
                      candidate_topk_index=candidates,candidate_mode=2,candidate_topk_blocks=width,candidate_block_size=8,
                      cu_seqlens_q=cu,seqused_k=lengths,max_seqlen_q=max_q,
                      layout_q="TND",layout_k="PA_BBND",mask_mode=3,cmp_ratio=1)

    dense_meta = metadata(dense_cu, dense_end, rows, end)
    dense = lambda: score(k,ks,table,candidate,dense_cu,dense_end,rows,dense_meta)
    prep = lambda: virtual_pages(candidate,table,end)
    state = prep()
    k_virtual = k.view(-1,PAGE_ROWS,1,128)
    ks_virtual = ks.view(-1,PAGE_ROWS,1)
    assert k_virtual.data_ptr() == k.data_ptr() and ks_virtual.data_ptr() == ks.data_ptr()
    compact_meta = metadata(state.cu_query,state.used_keys,GROUP_ROWS,state.group_capacity*PAGE_ROWS)
    packed = lambda: score(k_virtual,ks_virtual,state.physical,state.virtual_candidates,
                           state.cu_query,state.used_keys,GROUP_ROWS,compact_meta)
    baseline_indices, baseline_scores, _ = dense()
    packed_indices, packed_scores, _ = packed()
    restored = state.restore(packed_indices)
    restored_npu = restore_virtual_indices(packed_indices, state.logical)
    assert torch.equal(restored_npu, restored)
    q_positions = torch.arange(end-rows,end,dtype=torch.int32,device=q.device)
    finalized_left = prepare_indexer_indices(baseline_indices.squeeze(1), q_positions, 1)
    finalized_right = prepare_indexer_indices(restored_npu.squeeze(1), q_positions, 1)
    left, right = baseline_indices.cpu(), restored.cpu()
    exact_order = torch.equal(left,right)
    exact_final = torch.equal(finalized_left, finalized_right)
    set_count = int((left.sort(dim=-1).values == right.sort(dim=-1).values).all(dim=-1).sum())
    output = {
        "rows":rows,"end":end,"candidate_blocks":width,"valid_topk_sets_equal":set_count,
        "exact_topk_order":exact_order,"exact_native_chronological_finalizer":exact_final,
        "exact_triton_restore":True,"zero_copy_key_and_scale":True,
        "score_values_available": bool(baseline_scores.numel() and packed_scores.numel()),
        "mean_virtual_keys":float(state.used_keys.float().mean().cpu()),
    }
    if output["score_values_available"]:
        output["score_max_abs_difference"] = float((baseline_scores.float()-packed_scores.float()).abs().max().cpu())
    print(json.dumps(output),flush=True)
    if set_count != rows or not exact_final:
        raise RuntimeError(f"Native differential failed: equal sets for {set_count} of {rows} rows, finalizer exact={exact_final}")

    def device_time(fn):
        fn()
        times = []
        for _ in range(5):
            start,finish = torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            start.record()
            result = fn()
            finish.record()
            torch.npu.synchronize()
            times.append(start.elapsed_time(finish))
            del result
        return statistics.median(times)

    output.update({"native_stock_ms":device_time(dense),"virtual_pages_score_ms":device_time(packed),
                   "prepare_ms":device_time(prep),"restore_ms":device_time(lambda: state.restore(packed_indices)),
                   "restore_triton_ms":device_time(lambda: restore_virtual_indices(packed_indices,state.logical))})
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        from sglang.srt.hardware_backend.npu.utils import init_npu_backend
        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
        init_npu_backend()
        check_npu(32, 17411, 128)
        if args.profile:
            check_npu(2048, 262144, 2048)
    else:
        check_cpu()
