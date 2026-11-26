import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    _fp4_index_k_tile, _fp4_index_logits_from_k, _fp4_index_row_query,
)


@triton.jit
def _fp4_index_logits_paged_hoist_query_g1600(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    mask_ptr,
    out_ptr,
    L,
    page_size,
    row_stride,
    req_stride,
    mask_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    n_vis = tl.minimum(tl.load(lens_ptr + b), L)
    req = tl.load(req_ptr + b).to(tl.int64)
    q_even, q_odd, w = _fp4_index_row_query(
        q_ptr, w_ptr, b, stride_qb, stride_qh, stride_wb, H, HALF_D
    )
    for tile in range(tl.program_id(1), tl.cdiv(n_vis, BLOCK_L), tl.num_programs(1)):
        offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = offs_l < n_vis
        if HAS_MASK:
            valid = valid & tl.load(
                mask_ptr + b * mask_stride + offs_l, mask=offs_l < n_vis, other=False
            )
        slot = (
            tl.load(
                req_table_ptr + req * req_stride + offs_l * RATIO, mask=valid, other=0
            ).to(tl.int64)
            // RATIO
        )
        k_low, k_high = _fp4_index_k_tile(
            table_ptr, slot, valid, page_size, row_stride, BLOCK_L, HALF_D
        )
        logit = _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, valid)
        tl.store(out_ptr + b * out_stride + offs_l, logit, mask=offs_l < L)

def score_paged(q,weights,req,req_table,lens,table,page_size,max_len,ratio):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import _fp4_index_logits_paged_kernel
    assert q.dtype==torch.bfloat16 and q.shape[-1]==128
    assert ratio in (1,2) and req_table.stride(1)==1
    assert max_len<=req_table.shape[1]//ratio and table.dtype==torch.uint8
    batch,heads,_=q.shape;q=q.contiguous();weights=weights.to(torch.bfloat16).contiguous()
    req=req.contiguous();lens=lens.contiguous()
    # The stock paged kernel writes only visible prefixes. Initialize every
    # other score to the same -inf consumed by the stock full-width torch top-k.
    scores=torch.full((batch,max_len),-torch.inf,dtype=torch.float32,device=q.device)
    if not batch or not max_len:return scores
    # Bounded A2 scheduling budget; changes launch geometry, not mathematical work.
    workers=max(1,min(triton.cdiv(max_len,64),triton.cdiv(96,batch)))
    _fp4_index_logits_paged_kernel[(batch,workers)](
        q,weights,req,req_table,lens,table,None,scores,max_len,page_size,
        table.stride(0),req_table.stride(0),0,scores.stride(0),q.stride(0),q.stride(1),weights.stride(0),
        H=heads,HALF_D=64,RATIO=ratio,HAS_MASK=False,BLOCK_L=64,num_warps=4)
    return scores

def score_paged_double_grid(q,weights,req,req_table,lens,table,page_size,max_len,ratio):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import _fp4_index_logits_paged_kernel
    assert q.dtype==torch.bfloat16 and q.shape[-1]==128
    assert ratio in (1,2) and req_table.stride(1)==1
    assert max_len<=req_table.shape[1]//ratio and table.dtype==torch.uint8
    batch,heads,_=q.shape;q=q.contiguous();weights=weights.to(torch.bfloat16).contiguous()
    req=req.contiguous();lens=lens.contiguous()
    # The stock paged kernel writes only visible prefixes. Initialize every
    # other score to the same -inf consumed by the stock full-width torch top-k.
    scores=torch.full((batch,max_len),-torch.inf,dtype=torch.float32,device=q.device)
    if not batch or not max_len:return scores
    # Bounded A2 scheduling budget; changes launch geometry, not mathematical work.
    workers=max(1,min(triton.cdiv(max_len,64),2*triton.cdiv(96,batch)))
    _fp4_index_logits_paged_kernel[(batch,workers)](
        q,weights,req,req_table,lens,table,None,scores,max_len,page_size,
        table.stride(0),req_table.stride(0),0,scores.stride(0),q.stride(0),q.stride(1),weights.stride(0),
        H=heads,HALF_D=64,RATIO=ratio,HAS_MASK=False,BLOCK_L=64,num_warps=4)
    return scores

def score_paged_hoisted_query(q,weights,req,req_table,lens,table,page_size,max_len,ratio):
    assert q.dtype==torch.bfloat16 and q.shape[-1]==128
    assert ratio in (1,2) and req_table.stride(1)==1
    assert max_len<=req_table.shape[1]//ratio and table.dtype==torch.uint8
    batch,heads,_=q.shape;q=q.contiguous();weights=weights.to(torch.bfloat16).contiguous()
    req=req.contiguous();lens=lens.contiguous()
    # The stock paged kernel writes only visible prefixes. Initialize every
    # other score to the same -inf consumed by the stock full-width torch top-k.
    scores=torch.full((batch,max_len),-torch.inf,dtype=torch.float32,device=q.device)
    if not batch or not max_len:return scores
    # Bounded A2 scheduling budget; changes launch geometry, not mathematical work.
    workers=max(1,min(triton.cdiv(max_len,32),triton.cdiv(96,batch)))
    _fp4_index_logits_paged_hoist_query_g1600[(batch,workers)](
        q,weights,req,req_table,lens,table,None,scores,max_len,page_size,
        table.stride(0),req_table.stride(0),0,scores.stride(0),q.stride(0),q.stride(1),weights.stride(0),
        H=heads,HALF_D=64,RATIO=ratio,HAS_MASK=False,BLOCK_L=32,num_warps=4)
    return scores
