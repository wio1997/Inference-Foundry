"""Prepare xLLM's compact tensor lists from SGLang FuseEP mode-2 weights."""

from typing import NamedTuple

import torch
import torch.distributed as dist
import torch_npu


OLD_PER_RANK = 25
COMPACT_PER_RANK = 24
WORLD_SIZE = 16
FRACTAL_NZ = 29
ND = 2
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


def build_rank_lists(local, relocated, rank, compact_to_old, old_to_compact, *, scales=None):
    if not 0 <= rank < WORLD_SIZE:
        raise ValueError("Unexpected EP rank")
    if len(compact_to_old) != WORLD_SIZE * COMPACT_PER_RANK or len(old_to_compact) != WORLD_SIZE * OLD_PER_RANK:
        raise ValueError("Unexpected expert placement dimensions")
    device = local.gate_up.device
    if scales is None:
        scales = unpack_local_scales(local)
    gate_scales, down_scales = scales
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


def unpack_local_scales(local):
    device = local.gate_up.device
    return (
        unpack_mode2_scales(local.gate_up_scale, GATE_UP_SHAPE[-1], device),
        unpack_mode2_scales(local.down_scale, DOWN_SHAPE[-1], device),
    )


def move_expert(local, owner, destination, slot, rank, group, scales):
    """Broadcast ND payloads at startup and retain NZ weights at the destination."""
    source = dist.get_global_rank(group, owner)
    device = local.gate_up.device

    def transfer(shape, dtype, tensor, nz=False):
        if rank == owner:
            data = tensor()
            if nz:
                data = torch_npu.npu_format_cast(data, ND)
            data = data.contiguous()
        else:
            data = torch.empty(shape, dtype=dtype, device=device)
        dist.broadcast(data, src=source, group=group)
        if rank != destination:
            return None
        return torch_npu.npu_format_cast(data, FRACTAL_NZ) if nz else data

    gate_up = transfer(GATE_UP_SHAPE, torch.int8,
                       lambda: select_nz(local.gate_up, slot, GATE_UP_SHAPE), nz=True)
    gate_scale = transfer((GATE_UP_SHAPE[-1],), torch.float32, lambda: scales[0][slot])
    down = transfer(DOWN_SHAPE, torch.int8,
                    lambda: select_nz(local.down, slot, DOWN_SHAPE), nz=True)
    down_scale = transfer((DOWN_SHAPE[-1],), torch.float32, lambda: scales[1][slot])
    if rank == destination:
        return ExpertSlot(gate_up, gate_scale, down, down_scale)
    return None


def materialize_rank_lists(local, rank, group, compact_to_old, old_to_compact):
    """Call after weight postprocessing on every rank in the same layer order."""
    if dist.get_world_size(group) != WORLD_SIZE or dist.get_rank(group) != rank:
        raise ValueError("The compact placement requires the original EP16 group and rank order")
    if len(compact_to_old) != WORLD_SIZE * COMPACT_PER_RANK or len(old_to_compact) != WORLD_SIZE * OLD_PER_RANK:
        raise ValueError("Unexpected expert placement dimensions")
    if len(set(compact_to_old)) != len(compact_to_old) or any(
        not 0 <= old < len(old_to_compact) or old_to_compact[old] != new
        for new, old in enumerate(compact_to_old)
    ):
        raise ValueError("Inconsistent compact expert placement")

    scales = unpack_local_scales(local)
    relocated = {}
    for new, old in enumerate(compact_to_old):
        owner, slot = divmod(old, OLD_PER_RANK)
        destination = new // COMPACT_PER_RANK
        if owner != destination:
            moved = move_expert(local, owner, destination, slot, rank, group, scales)
            if moved is not None:
                relocated[old] = moved
    return build_rank_lists(local, relocated, rank, compact_to_old, old_to_compact, scales=scales)


def remap_ids(physical_ids, active_rows, lookup):
    safe_ids = physical_ids.masked_fill(~active_rows.unsqueeze(-1), 0)
    return torch.index_select(lookup, 0, safe_ids.reshape(-1).long()).view_as(physical_ids)
