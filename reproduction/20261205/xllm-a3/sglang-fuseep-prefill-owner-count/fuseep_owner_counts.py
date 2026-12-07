"""Local counts of active expert routes per owning EP rank on Ascend."""

import torch
import triton
import triton.language as tl


_OWNER_COUNT = 16
_EXPERTS_PER_OWNER = 25
_TOP_K = 6
_BLOCK = 1024


@triton.jit
def _partial_counts(ids, active, partial, edges: tl.constexpr, blocks: tl.constexpr,
                    block: tl.constexpr, owners: tl.constexpr, experts_per_owner: tl.constexpr,
                    top_k: tl.constexpr):
    part = tl.program_id(0)
    owner = tl.program_id(1)
    edge = part * block + tl.arange(0, block)
    expert = tl.load(ids + edge, edge < edges, other=0)
    valid = tl.load(active + edge // top_k, edge < edges, other=False)
    first = owner * experts_per_owner
    if owner == owners:
        selected = (expert < 0) | (expert >= owners * experts_per_owner)
    else:
        selected = (expert >= first) & (expert < first + experts_per_owner)
    count = tl.sum((valid & selected).to(tl.int32), axis=0)
    tl.store(partial + owner * blocks + part, count)


@triton.jit
def _combine(partial, output, blocks: tl.constexpr, block: tl.constexpr):
    owner = tl.program_id(0)
    index = tl.arange(0, block)
    value = tl.load(partial + owner * blocks + index, index < blocks, other=0)
    tl.store(output + owner, tl.sum(value, axis=0))


def owner_counts(ids, active):
    """Return 16 owner counts and one count of invalid active expert IDs."""
    rows, top_k = ids.shape
    if top_k != _TOP_K or ids.dtype != torch.int32 or active.dtype != torch.bool:
        raise ValueError("Unexpected W8A8 routing dtype or top-k width")
    if active.shape != (rows,) or active.device != ids.device:
        raise ValueError("Active mask does not match routing rows")
    if not ids.is_contiguous() or not active.is_contiguous():
        raise ValueError("Owner counting requires contiguous routing metadata")
    if not rows:
        return torch.zeros(_OWNER_COUNT + 1, dtype=torch.int32, device=ids.device)
    edges = rows * top_k
    blocks = triton.cdiv(edges, _BLOCK)
    partial = torch.empty((_OWNER_COUNT + 1, blocks), dtype=torch.int32, device=ids.device)
    output = torch.empty((_OWNER_COUNT + 1,), dtype=torch.int32, device=ids.device)
    _partial_counts[(blocks, _OWNER_COUNT + 1)](
        ids, active, partial, edges, blocks, _BLOCK, _OWNER_COUNT, _EXPERTS_PER_OWNER, top_k,
    )
    _combine[(_OWNER_COUNT + 1,)](partial, output, blocks, triton.next_power_of_2(blocks))
    return output
