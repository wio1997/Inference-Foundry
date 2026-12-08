"""Ascend A3 prefill using BF16 SWA and the physical compressed CA cache."""

import torch
import triton
import triton.language as tl

from deepinfer.ascend_910c.ops.attention_decode import decode_mla_mqa_sparse
from deepinfer.ascend_910c.ops.merge_physical_ca import merge_attention_values
from deepinfer.model_executor.layers.attention_backend import prefill_attn_varlen_sparse


@triton.jit(do_not_specialize=["COUNT"])
def _segments_to_slots(SEGMENTS, OUTPUT, COUNT, BLOCK_SIZE: tl.constexpr):
    column = tl.arange(0, BLOCK_SIZE)
    for index in range(tl.program_id(0), COUNT, tl.num_programs(0)):
        descriptor = SEGMENTS + index * 4
        block = tl.load(descriptor)
        begin = tl.load(descriptor + 1)
        end = tl.load(descriptor + 2)
        destination = tl.load(descriptor + 3)
        slot = tl.where(block >= 0, block * BLOCK_SIZE + begin + column, -2)
        tl.store(OUTPUT + destination + column, slot, column < end - begin)


def prefill_physical_ca(query, swa, packed_ca, swa_indices, ca_indices, segments, total_ca, scale, sink, schedules):
    """Consume the same selected keys and apply the attention sink once."""
    blocks, block_size, _, record_bytes = packed_ca.shape
    if block_size not in (64, 128) or record_bytes not in (288, 528) or packed_ca.dtype != torch.uint8:
        raise ValueError("Unsupported A3 physical CA geometry")
    if not segments.is_contiguous() or segments.shape[0] == 0 or total_ca <= 0:
        raise ValueError("Expected the complete contiguous CA load plan")
    key = ("prefill.physical-ca-slots", segments.data_ptr(), total_ca, block_size, blocks)
    if key not in schedules:
        slots = torch.empty((total_ca,), dtype=torch.int32, device=query.device)
        _segments_to_slots[(min(48, segments.shape[0]),)](segments, slots, segments.shape[0], block_size)
        schedules[key] = slots
    valid_ca = (ca_indices >= 0) & (ca_indices < total_ca)
    logical = torch.where(valid_ca, ca_indices, 0)
    physical = schedules[key].index_select(0, logical.reshape(-1)).view_as(ca_indices)
    physical.masked_fill_(~valid_ca, -1)
    zero_count = (physical == -2).sum(dim=-1, dtype=torch.int32)
    ca_present = (physical >= 0).any(dim=-1)
    physical.clamp_min_(-1)
    swa_present = (swa_indices >= 0).any(dim=-1)

    swa_output, swa_lse = prefill_attn_varlen_sparse(query, swa, swa_indices, scale)
    no_sink_key = ("prefill.physical-ca-no-sink", query.size(1))
    if no_sink_key not in schedules:
        schedules[no_sink_key] = torch.full((query.size(1),), -1e30, dtype=torch.float32, device=query.device)
    ca_output, ca_lse = decode_mla_mqa_sparse(
        query, packed_ca, query.size(-1), physical, None, scale, schedules[no_sink_key], backend_metadata=schedules,
    )
    swa_lse = swa_lse.masked_fill(~swa_present[:, None], -torch.inf)
    ca_lse = ca_lse.masked_fill(~ca_present[:, None], -torch.inf)
    lse = torch.logaddexp(torch.logaddexp(swa_lse, ca_lse), zero_count.float().log()[:, None])
    total = torch.logaddexp(lse, sink)
    swa_weight = torch.exp(swa_lse - total)
    ca_weight = torch.exp(ca_lse - total)
    return merge_attention_values(swa_output, ca_output, swa_weight, ca_weight)
