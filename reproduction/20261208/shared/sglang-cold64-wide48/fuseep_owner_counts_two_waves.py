"""Count both 48K Prefill dispatch waves using one existing partial and one combine kernel."""

import torch
import triton
import triton.language as tl

from fuseep_owner_counts import _BLOCK, _EXPERTS_PER_OWNER, _OWNER_COUNT, _TOP_K, _partial_counts


_SPLIT_ROWS = 2048
_MAX_ROWS = 3072


@triton.jit
def _combine_waves(partial, output, blocks: tl.constexpr, slots: tl.constexpr,
                   split_block: tl.constexpr, owner_slots: tl.constexpr):
    slot = tl.program_id(0)
    wave = slot // owner_slots
    owner = slot % owner_slots
    index = tl.arange(0, slots)
    included = (index < blocks) & ((index < split_block) == (wave == 0))
    subtotal = tl.load(partial + owner * blocks + index, included, other=0)
    tl.store(output + slot, tl.sum(subtotal, axis=0))


def two_wave_owner_counts(ids, active):
    """Return exact owner totals and the invalid-index bin for both waves."""
    rows, routes = ids.shape
    if routes != _TOP_K or ids.dtype != torch.int32 or active.dtype != torch.bool or rows > _MAX_ROWS:
        raise ValueError("Expected the verified 3072-row top-6 route contract")
    if active.shape != (rows,) or active.device != ids.device:
        raise ValueError("Route mask must match local rows and device")
    if not ids.is_contiguous() or not active.is_contiguous():
        raise ValueError("Owner counting requires contiguous routing metadata")
    owner_slots = _OWNER_COUNT + 1
    if rows == 0:
        return torch.zeros((2, owner_slots), dtype=torch.int32, device=ids.device)
    split_block, leftover = divmod(_SPLIT_ROWS * _TOP_K, _BLOCK)
    if leftover:
        raise ValueError("A route-count tile straddles both dispatch waves")
    edges = rows * _TOP_K
    blocks = triton.cdiv(edges, _BLOCK)
    partial = torch.empty((owner_slots, blocks), dtype=torch.int32, device=ids.device)
    result = torch.empty((2, owner_slots), dtype=torch.int32, device=ids.device)
    _partial_counts[(blocks, owner_slots)](
        ids, active, partial, edges, blocks, _BLOCK, _OWNER_COUNT, _EXPERTS_PER_OWNER, _TOP_K,
    )
    _combine_waves[(2 * owner_slots,)](partial, result, blocks, triton.next_power_of_2(blocks),
                                     split_block, owner_slots)
    return result
