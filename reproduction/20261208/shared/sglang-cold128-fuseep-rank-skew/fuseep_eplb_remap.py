"""Fuse NPU replica lookup using draws from the existing Torch generator."""

import os
from time import time_ns

import torch
import triton
import triton.language as tl

_TRACE_FREQUENTLY = os.getenv("SGLANG_TASK18_EPLB_TRACE") == "1"
_calls = 0


@triton.jit(do_not_specialize=["elements"])
def _remap(ids, draws, replica_counts, slot_map, output,
           elements, logical_experts: tl.constexpr,
           slots_per_expert: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    in_bounds = offset < elements
    logical = tl.load(ids + offset, in_bounds, other=0).to(tl.int32)
    # Match valid negative Torch indices used in padded fixture rows.
    logical = tl.where(logical < 0, logical + logical_experts, logical)
    valid = in_bounds & (logical >= 0) & (logical < logical_experts)
    copies = tl.load(replica_counts + logical, valid, other=1).to(tl.int32)
    draw = tl.load(draws + offset, in_bounds, other=0).to(tl.int32)
    column = draw % tl.maximum(copies, 1)
    slot = tl.load(slot_map + logical * slots_per_expert + column, valid & (copies > 0), other=0)
    tl.store(output + offset, slot, in_bounds)


def remap(ids, draws, counts, slots):
    """Map valid logical IDs to physical slots without advancing the RNG."""
    if ids.shape != draws.shape or draws.dtype != torch.int32 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Unexpected expert ID or RNG tensor")
    if counts.ndim != 1 or slots.ndim != 2 or counts.numel() != slots.size(0):
        raise ValueError("Unexpected expert replica table")
    if ids.device.type != "npu" or not all(
        x.device == ids.device and x.is_contiguous() for x in (ids, draws, counts, slots)
    ):
        raise ValueError("Expert remap requires contiguous tensors on one NPU")
    result = torch.empty_like(ids)
    elements = ids.numel()
    if elements:
        block = 256
        _remap[(triton.cdiv(elements, block),)](
            ids, draws, counts, slots, result, elements, counts.numel(), slots.size(1), block,
        )
        if _TRACE_FREQUENTLY:
            global _calls
            _calls += 1
            if _calls % 256 == 0:
                rank = torch.distributed.get_rank()
                print(f"TASK18_FUSED_EPLB rank={rank} calls={_calls} wall_ns={time_ns()}", flush=True)
    return result
