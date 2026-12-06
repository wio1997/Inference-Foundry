"""Separate page placement, sparse gather, and batch scheduling in A3 native MLA."""

import argparse
import json

import torch

from probe_deepinfer_prefill_native_smla import case, native_full_rows, oracle


def make_pages(keys, placement):
    pages = keys.view(-1, 128, 1, 512)
    slots = torch.arange(pages.size(0), dtype=torch.int32, device=keys.device)
    if placement == "identity":
        return pages, slots[None, :]
    if placement == "reverse":
        order = torch.flip(slots, (0,))
    else:
        order = torch.randperm(slots.numel(), generator=torch.Generator().manual_seed(84037)).int().to(slots.device)
    inverse = torch.empty_like(slots)
    inverse.scatter_(0, order.long(), slots)
    return pages[order.long()].contiguous(), inverse[None, :]


def run_native(query, pages, table, indices, scale, sink, *, singleton=False):
    rows, heads, dimension = query.shape
    requests = rows if singleton else 1
    q_max = 1 if singleton else rows
    kv_rows = pages.size(0) * pages.size(1)
    cu = torch.arange(0, rows+1, q_max, device=query.device, dtype=torch.int32)
    ends = torch.full((requests,), kv_rows, dtype=torch.int32, device=query.device)
    lengths = torch.full((rows,1), indices.size(-1), dtype=torch.int32, device=query.device)
    table = table.expand(requests, -1).contiguous()
    options = dict(cmp_ratio=0, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=0, ori_win_right=0,
                   layout_q="TND", layout_kv="PA_BBND", topk_value_mode=1)
    op = torch.ops._C_ascend
    metadata = op.npu_sparse_flash_mla_metadata(
        heads,1,dimension,cu_seqlens_q=cu,seqused_ori_kv=ends,ori_topk_length=lengths,
        batch_size=requests,max_seqlen_q=q_max,max_seqlen_ori_kv=kv_rows,ori_topk=indices.size(-1),
        has_ori_kv=True,has_cmp_kv=False,**options,
    )
    data, lse = op.npu_sparse_flash_mla(
        query,ori_kv=pages,ori_sparse_indices=indices,ori_block_table=table,
        cu_seqlens_q=cu,seqused_ori_kv=ends,ori_topk_length=lengths,sinks=sink,
        metadata=metadata,softmax_scale=scale,return_softmax_lse=True,**options,
    )
    return data,lse.reshape(rows,heads)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=512)
    args = parser.parse_args()

    import torch_npu
    import vllm_ascend.vllm_ascend_C

    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    rows = args.rows
    q, k, indices, scale, sink, _ = case(rows,64,640,16384,False,"npu:0",1266,sorted_unique=True)
    sampled = sorted({*range(0,rows,max(1,rows//16)), rows//2, rows-2, rows-1})
    expected, expected_lse = oracle(q[sampled],k,indices[sampled],scale,sink,None)
    baseline, baseline_lse = native_full_rows(q,k,indices,scale,sink)
    baseline = baseline.cpu()
    baseline_lse = baseline_lse.cpu()

    for placement, chunk, singleton in (
        ("identity",rows,False),("reverse",rows,False),("random",rows,False),
        ("identity",min(128,rows),False),("identity",min(32,rows),False),
        ("identity",min(32,rows),True),
    ):
        pages, table = make_pages(k,placement)
        parts, lse_parts = [], []
        for start in range(0,rows,chunk):
            end = start+chunk
            val,lse = run_native(q[start:end],pages,table,indices[start:end],scale,sink,singleton=singleton)
            parts.append(val.cpu())
            lse_parts.append(lse.cpu())
        val,lse = torch.cat(parts),torch.cat(lse_parts)
        errors = (val[sampled].float()-expected).abs().flatten(1).amax(dim=1)
        print(json.dumps({
            "placement":placement,"queries_per_call":chunk,"singleton_requests":singleton,
            "original_logical_page_content_preserved":True,"sampled_rows":len(sampled),
            "max_absolute_error":float(errors.max()),
            "rows_above_0_003":[row for row,error in zip(sampled,errors.tolist()) if error>0.003],
            "max_absolute_lse_error":float((lse[sampled]-expected_lse).abs().max()),
            "max_output_change_from_reference_native":float((val.float()-baseline.float()).abs().max()),
            "max_lse_change_from_reference_native":float((lse-baseline_lse).abs().max()),
        }),flush=True)


if __name__ == "__main__":
    main()
