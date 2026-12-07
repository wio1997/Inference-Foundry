"""Coalesce repeated logical experts if one sender's busiest peer does not grow."""

import torch
import triton
import triton.language as tl


@triton.jit
def _coalesce_without_peak_growth(logical, physical, output, size: tl.constexpr, block: tl.constexpr):
    lane = tl.arange(0, block)
    live = lane < size
    ids = tl.load(logical + lane, live, other=-1)
    original = tl.load(physical + lane, live, other=0)
    dispatched = live & (ids >= 0)
    same = dispatched[:, None] & dispatched[None, :] & (ids[:, None] == ids[None, :])
    first = tl.min(tl.where(same, lane[None, :], block), axis=1)
    grouped = tl.gather(original, tl.minimum(first, block - 1), axis=0)
    grouped = tl.where(dispatched, grouped, original)

    owners = tl.arange(0, 16)
    original_counts = tl.sum((dispatched[None, :] & (owners[:, None] == original[None, :] // 25)).to(tl.int32), axis=1)
    grouped_counts = tl.sum((dispatched[None, :] & (owners[:, None] == grouped[None, :] // 25)).to(tl.int32), axis=1)
    allowed = tl.max(grouped_counts, axis=0) <= tl.max(original_counts, axis=0)
    tl.store(output + lane, tl.where(allowed, grouped, original), live)


def coalesce_without_peak_growth(logical, physical):
    """Retain the original routing when coalescing raises the sender's peak."""
    size = logical.numel()
    result = torch.empty_like(physical)
    _coalesce_without_peak_growth[(1,)](logical, physical, result, size, triton.next_power_of_2(size))
    return result
