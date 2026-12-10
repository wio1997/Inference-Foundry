"""Prepare xLLM's compact tensor lists from SGLang FuseEP mode-2 weights."""

from typing import NamedTuple

import torch
import torch_npu


OLD_PER_RANK = 25
COMPACT_PER_RANK = 24
WORLD_SIZE = 16
FRACTAL_NZ = 29
GATE_UP_SHAPE = (5120, 4608)
DOWN_SHAPE = (2304, 5120)


class ExpertSlot(NamedTuple):
    gate_up: torch.Tensor
    gate_up_scale: torch.Tensor
    down: torch.Tensor
    down_scale: torch.Tensor


def unpack_mode2_scales(packed, width, device):
    if packed.dtype != torch.int64 or packed.numel() % width:
        raise ValueError("Expected flattened INT64 containers for signed FP32 scale bits")
    # Mode 2 sign-extends the FP32 bit pattern through an INT32 NumPy array.
    # Recover those exact bits instead of performing an INT64-to-FP32 conversion.
    return packed.to(device="cpu", dtype=torch.int32).view(torch.float32).reshape(-1, width).to(device)


def select_nz(weight, slot, shape):
    if tuple(weight.shape) != (OLD_PER_RANK, *shape) or weight.dtype != torch.int8:
        raise ValueError("Unexpected packed mode-2 expert tensor")
    if torch_npu.get_npu_format(weight) != FRACTAL_NZ:
        raise ValueError("Expected the physical FuseEP weight in FRACTAL_NZ")
    view = weight.select(0, slot)
    assert torch_npu.get_npu_format(view) == FRACTAL_NZ
    assert view.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    assert view.storage_offset() == weight.storage_offset() + slot * view.numel()
    return view


def build_rank_lists(local, relocated, rank, compact_to_old, old_to_compact):
    if not 0 <= rank < WORLD_SIZE:
        raise ValueError("Unexpected EP rank")
    if len(compact_to_old) != WORLD_SIZE * COMPACT_PER_RANK or len(old_to_compact) != WORLD_SIZE * OLD_PER_RANK:
        raise ValueError("Unexpected expert placement dimensions")
    device = local.gate_up.device
    gate_scales = unpack_mode2_scales(local.gate_up_scale, GATE_UP_SHAPE[-1], device)
    down_scales = unpack_mode2_scales(local.down_scale, DOWN_SHAPE[-1], device)
    assert gate_scales.size(0) == down_scales.size(0) == OLD_PER_RANK
    begin = rank * COMPACT_PER_RANK
    experts = []
    for old_id in compact_to_old[begin:begin + COMPACT_PER_RANK]:
        owner, slot = divmod(old_id, OLD_PER_RANK)
        if owner == rank:
            expert = ExpertSlot(
                select_nz(local.gate_up, slot, GATE_UP_SHAPE), gate_scales[slot],
                select_nz(local.down, slot, DOWN_SHAPE), down_scales[slot],
            )
        else:
            expert = relocated[old_id]
            for weight, shape in ((expert.gate_up, GATE_UP_SHAPE), (expert.down, DOWN_SHAPE)):
                assert weight.device == device and weight.dtype == torch.int8 and tuple(weight.shape) == shape
                assert torch_npu.get_npu_format(weight) == FRACTAL_NZ
            assert expert.gate_up_scale.dtype == expert.down_scale.dtype == torch.float32
            assert expert.gate_up_scale.device == expert.down_scale.device == device
            assert tuple(expert.gate_up_scale.shape) == (GATE_UP_SHAPE[-1],)
            assert tuple(expert.down_scale.shape) == (DOWN_SHAPE[-1],)
        experts.append(expert)
    lookup = torch.tensor(old_to_compact, dtype=torch.int32, device=device)
    return tuple(list(block) for block in zip(*experts)), lookup


def remap_ids(physical_ids, active_rows, lookup):
    safe_ids = physical_ids.masked_fill(~active_rows.unsqueeze(-1), 0)
    return torch.index_select(lookup, 0, safe_ids.reshape(-1).long()).view_as(physical_ids)
