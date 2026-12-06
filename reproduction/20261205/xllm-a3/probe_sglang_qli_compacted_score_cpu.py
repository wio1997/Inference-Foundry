"""Check compacted QLI score and index semantics against dense masking."""

import json

import torch

from sglang_qli_candidate_compaction import compact_candidate_blocks


def scores(q, k, weights, query_scale, key_scale, accumulation_dtype=torch.float32):
    """The 910C INT8 golden fixture's FP16 scale and intermediate rounding."""
    raw = torch.matmul(q.float(), k.float().T)
    qk = (raw / 1024).clamp_min_(0).to(torch.float16)
    head_weights = (weights * query_scale).to(accumulation_dtype)
    return (qk.to(accumulation_dtype) * head_weights[:, :, None]).sum(dim=1) * key_scale.to(accumulation_dtype)


def valid_topk(values, logical_indices, eligible, topk):
    order = values.masked_fill(~eligible, float("-inf")).argsort(dim=-1, descending=True, stable=True)
    take = order[:, :topk]
    return torch.where(eligible.gather(-1, take), logical_indices.gather(-1, take), -1)


def main():
    torch.set_num_threads(2)
    q_rows, k_rows, head_count, width, block_size, page_size = 12, 4201, 32, 128, 8, 128
    generator = torch.Generator().manual_seed(172018)
    q = torch.randint(-32, 33, (q_rows, head_count, width), dtype=torch.int8, generator=generator)
    q[2].zero_()
    weight = torch.randn((q_rows, head_count), generator=generator).half().mul_(0.25)
    query_scale = torch.rand((q_rows, head_count), generator=generator).half().add_(0.125)
    pages = (k_rows + page_size - 1) // page_size
    key_storage = torch.randint(-32, 33, (pages*page_size, width), dtype=torch.int8, generator=generator)
    key_scale = torch.rand(pages*page_size, generator=generator).half().add_(0.125)
    block_table = torch.randperm(pages, generator=generator)
    all_keys = torch.arange(k_rows)
    visible = torch.tensor([0,3,3961,4201,3664,3712,3888,4192,4000,101,421,4201], dtype=torch.int32)
    candidate_blocks = torch.stack([torch.randperm((k_rows+block_size-1)//block_size, generator=generator)[:256]
                                   for _ in range(q_rows)]).int()
    candidate_blocks[:, :4] = torch.tensor([0,0,-1,99999])
    packed, membership, count = compact_candidate_blocks(candidate_blocks, visible, k_rows, block_size)

    def storage_rows(logical):
        return block_table[logical // page_size]*page_size + logical % page_size

    maximum_delta = 0.0
    unequal_f32 = 0
    checked = 0
    exact_topk = True
    for g,num_blocks in enumerate(count.tolist()):
        section=slice(4*g,4*(g+1))
        selected=(packed[g,:num_blocks,None]*block_size+torch.arange(block_size)).reshape(-1).long()
        keys=selected.clamp(max=k_rows-1)
        slot=storage_rows(keys)
        short=scores(q[section],key_storage[slot],weight[section],query_scale[section],key_scale[slot])
        long_slot=storage_rows(all_keys)
        full=scores(q[section],key_storage[long_slot],weight[section],query_scale[section],key_scale[long_slot])
        valid_source=candidate_blocks[section]
        # Independent membership from each original row's own candidate list.
        dense_mask=torch.stack([torch.isin(all_keys//block_size,row) for row in valid_source])
        dense_mask &= all_keys < visible[section,None]
        bits=(1 << torch.arange(4))[:,None]
        eligible=((membership[g,:num_blocks]&bits)!=0).repeat_interleave(block_size,dim=-1)
        eligible &= (selected<visible[section,None])&(selected<k_rows)
        assert torch.equal(eligible, dense_mask[:, keys] & (selected < k_rows))
        assert torch.equal(eligible.sum(dim=-1), dense_mask.sum(dim=-1))
        candidate_scores = short[eligible]
        baseline_scores = full[:, keys][eligible]
        checked += candidate_scores.numel()
        unequal_f32 += int((candidate_scores != baseline_scores).sum())
        if candidate_scores.numel():
            maximum_delta = max(maximum_delta, float((candidate_scores - baseline_scores).abs().max()))
        exact_short = scores(q[section], key_storage[slot], weight[section], query_scale[section],
                             key_scale[slot], accumulation_dtype=torch.float64)
        exact_full = scores(q[section], key_storage[long_slot], weight[section], query_scale[section],
                            key_scale[long_slot], accumulation_dtype=torch.float64)
        assert torch.equal(exact_short[eligible], exact_full[:, keys][eligible])
        original_picks = valid_topk(full, all_keys[None, :].expand(4, -1), dense_mask, 512)
        packed_picks = valid_topk(short, selected[None, :].expand(4, -1), eligible, 512)
        exact_topk = exact_topk and torch.equal(original_picks, packed_picks)
    print(json.dumps({
        "float64_accumulated_reference_exact": True,
        "float32_scores_exact": unequal_f32 == 0,
        "float32_distinct_scores": unequal_f32,
        "float32_checked_scores": checked,
        "float32_selected_512_ordered_indices_exact": exact_topk,
        "queries": q_rows, "keys": k_rows, "includes_empty_row_and_tie": True,
        "reordered_physical_page_table": True, "max_score_difference": maximum_delta,
    }), flush=True)
    assert exact_topk


if __name__ == "__main__":
    main()
