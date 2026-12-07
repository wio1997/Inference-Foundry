"""Row-local preparation for the existing SGLang TP4 QLI path."""
import torch
from qli_query_rows import call_local_qli

def prepare_local_qli(
    partition, query, weights, positions, key, key_scale, block_table,
    *, mode, candidates, candidate_blocks, candidate_block_size, topk,
    quantize_query, finalize_indices, gather_into, indices_output, lengths_output,
):
    """Keep the established ordered gather, while preparing only owned rows."""
    plan=partition.plan
    assert plan.world==4 and plan.rows==2048 and plan.total_rows==8192
    assert query.shape[0]==weights.shape[0]==positions.shape[0]==plan.total_rows
    rows=slice(plan.start,plan.end)
    q,scale=quantize_query(query[rows])
    local_weights = weights[rows].to(torch.float16)
    virtual_pages = getattr(partition, "virtual_pages", None)
    local = published = baseline = None
    if virtual_pages is not None and mode == 1:
        virtual_pages.observe_source(plan.ratio)
    if virtual_pages is not None and mode == 2:
        local = virtual_pages.score(
            partition, q, scale, local_weights, key, key_scale, block_table,
            candidates, candidate_blocks, candidate_block_size, topk,
        )
    if local is None or virtual_pages.verify:
        baseline, published = call_local_qli(
            partition.bindings, plan, q, scale, local_weights, key, key_scale,
            block_table, partition.metadata, mode=mode, candidates=candidates, topk=topk,
            candidate_blocks=candidate_blocks, candidate_block_size=candidate_block_size,
            query_is_local=True,
        )
    if local is None:
        local, baseline = baseline, None
    assert tuple(local.shape) == (plan.rows, 1, topk)
    finalized = finalize_indices(local.squeeze(1), positions[rows], plan.ratio)
    if baseline is not None:
        reference = finalize_indices(baseline.squeeze(1), positions[rows], plan.ratio)
        equal = torch.equal(finalized, reference)
        virtual_pages.record_check(
            partition, equal, positions, candidates, block_table, finalized, reference,
        )
        if not equal:
            raise RuntimeError("Compact QLI changed finalized logical token positions")
    assert finalized.dtype==torch.int32 and finalized.is_contiguous()
    expected=(plan.total_rows,topk)
    full=finalized.new_empty(expected) if indices_output is None else indices_output
    assert tuple(full.shape)==expected and full.dtype==torch.int32
    assert full.device==finalized.device and full.is_contiguous()
    gather_into(full,finalized)
    if lengths_output is not None:
        assert tuple(lengths_output.shape)==(plan.total_rows,1) and lengths_output.is_contiguous()
        assert lengths_output.dtype==torch.int32 and lengths_output.device==full.device
        # Same validity reduction as the pinned 8192x512 finalizer fallback.
        torch.sum(full>=0,dim=-1,keepdim=True,dtype=torch.int32,out=lengths_output)
    whole_candidates=None
    if mode==1:
        assert published.shape[0]==plan.rows
        whole_candidates=published.new_empty((plan.total_rows,*published.shape[1:]))
        gather_into(whole_candidates,published.contiguous())
    return full,whole_candidates
