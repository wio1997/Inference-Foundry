"""Native eager Prefill route for the validated 910C W8A8 model geometry."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _fragment_counts(ids, active, output, rows, chunk_rows: tl.constexpr,
                     with_mask: tl.constexpr, tile: tl.constexpr):
    fragment = tl.program_id(0)
    owner = tl.program_id(1)
    r = tl.arange(0, tile)
    row = fragment * chunk_rows + r // 6
    live = (r < chunk_rows * 6) & (row < rows)
    if with_mask:
        selected = tl.load(active + row, live, other=0) != 0
        live = live & selected
    idx = tl.load(ids + row * 6 + r % 6, live, other=0)
    if owner == 16:
        selected = (idx < 0) | (idx >= 384)
    else:
        selected = (idx >= owner * 24) & (idx < (owner + 1) * 24)
    result = tl.sum((live & selected).to(tl.int32), axis=0)
    tl.store(output + fragment * 17 + owner, result)


def _fragment_owner_counts(ids, active, chunks, chunk_rows):
    rows = ids.shape[0]
    if ids.ndim != 2 or ids.shape[1] != 6:
        raise ValueError("Expected six routed expert slots per source row")
    if active is not None and (active.numel() != rows or active.device != ids.device):
        raise ValueError("Active route mask does not match the source IDs")
    if not rows:
        return torch.zeros((chunks, 17), dtype=torch.int32, device=ids.device)
    routed = ids.contiguous()
    mask = routed if active is None else active.reshape(-1).contiguous()
    out = torch.empty((chunks, 17), dtype=torch.int32, device=ids.device)
    _fragment_counts[(chunks, 17)](
        routed, mask, out, rows, chunk_rows, active is not None,
        triton.next_power_of_2(chunk_rows * 6),
    )
    return out


class NativeW8Prefill:
    def __init__(self, ep_group, device, capacity, max_receive=8192):
        from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import scale_from_float_to_int64
        from deepinfer import PLATFORM

        self.ep_group = ep_group
        self.capacity = capacity
        self.fragments = 4
        self.chunk_rows = (capacity + self.fragments * 32 - 1) // (self.fragments * 32) * 32
        self.hccl_buffer_mib = 56
        self.max_receive = max_receive
        self.forward = mega_moe
        self.pack_scale = scale_from_float_to_int64
        # The dedicated communicator serves an initialization collective;
        # MegaMoE requests its own symmetric payload buffer separately.
        options = PLATFORM.get_distributed_options()
        options.hccl_config = {"hccl_buffer_size": self.hccl_buffer_mib, "group_name": f"deepinfer_prefill_recv_{max_receive}"}
        self.group = dist.new_group(
            dist.get_process_group_ranks(ep_group),
            backend="hccl",
            pg_options=options,
            use_local_synchronization=True,
        )
        dist.all_reduce(torch.ones(1, dtype=torch.int32, device=device), group=self.group)
        self.buffer = get_symm_buffer_for_mega_moe(
            self.group, 384, self.chunk_rows, 6, 5120, 2304,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            max_recv_token_num=max_receive,
        )
        self.activations = torch.zeros((self.chunk_rows, 5120), dtype=torch.bfloat16, device=device)
        self.ids = torch.zeros((self.chunk_rows, 6), dtype=torch.int32, device=device)
        self.weights = torch.zeros((self.chunk_rows, 6), dtype=torch.float32, device=device)
        self.active = torch.zeros(self.chunk_rows, dtype=torch.bool, device=device)

    def make_layer(self, w13, w2, scale13, scale2):
        # The caller enables this path only for static expert placements.
        first_scale = self.pack_scale(scale13).reshape(w13.shape[0], w13.shape[-1])
        second_scale = self.pack_scale(scale2).reshape(w2.shape[0], w2.shape[-1])
        return NativeW8PrefillLayer(
            self, list(w13.unbind()), list(w2.unbind()),
            list(first_scale.unbind()), list(second_scale.unbind()),
        )

    def close(self):
        torch.npu.synchronize()
        dist.barrier(group=self.group)
        self.buffer.destroy()
        dist.destroy_process_group(self.group)


class NativeW8PrefillLayer:
    def __init__(self, owner, w13, w2, scale13, scale2):
        self.owner = owner
        self.w13 = w13
        self.w2 = w2
        self.scale13 = scale13
        self.scale2 = scale2

    def can_dispatch(self, indices, valid_mask):
        owner = self.owner
        if indices.shape[0] > owner.capacity:
            raise ValueError("Prefill rows exceed the native CP padding bound")
        sizes = _fragment_owner_counts(indices, valid_mask, owner.fragments, owner.chunk_rows)
        dist.all_reduce(sizes, op=dist.ReduceOp.SUM, group=owner.ep_group)
        maximum = sizes[:, :16].max()
        invalid = sizes[:, 16].sum()
        # The caller only invokes this check on eager Prefill. Use the
        # same localized readback scope as the community AllToAll path.
        from deepinfer.utils import allow_cuda_sync

        with allow_cuda_sync():
            received = int(torch.where(invalid > 0, -invalid, maximum).item())
        if received < 0:
            raise ValueError(f"Capped Prefill received {-received} invalid active expert routes")
        return received <= owner.max_receive

    def __call__(self, hidden_states, indices, probabilities, valid_mask, expert_count):
        owner = self.owner
        rows = hidden_states.shape[0]
        if rows > owner.capacity:
            raise ValueError("Prefill rows exceed the native CP padding bound")

        output = torch.empty_like(hidden_states)
        # Even a DP with no local rows participates in every round, preserving
        # the same EP collective order and the accumulation of counts.
        for offset in range(0, owner.fragments * owner.chunk_rows, owner.chunk_rows):
            start = min(offset, rows)
            end = min(offset + owner.chunk_rows, rows)
            mask = None if valid_mask is None else valid_mask[start:end]
            result = self._run_chunk(hidden_states[start:end], indices[start:end],
                                     probabilities[start:end], mask, expert_count)
            if start != end:
                output[start:end].copy_(result)
        return output

    def _run_chunk(self, hidden_states, indices, probabilities, valid_mask, expert_count):
        owner = self.owner
        rows = hidden_states.shape[0]
        owner.active[rows:].zero_()
        if valid_mask is None:
            owner.active[:rows].fill_(True)
        else:
            owner.active[:rows].copy_(valid_mask.reshape(-1))
        owner.ids[:rows].copy_(indices)
        owner.ids[rows:].zero_()
        owner.weights[:rows].copy_(probabilities)
        owner.weights[rows:].zero_()

        activations = hidden_states
        if rows != owner.chunk_rows:
            owner.activations[:rows].copy_(hidden_states)
            owner.activations[rows:].zero_()
            activations = owner.activations

        routed, counts = owner.forward(
            activations, torch.where(owner.active[:, None], owner.ids, 0),
            owner.weights, self.w13, self.w2, owner.buffer,
            l1_weights_sf=self.scale13, l2_weights_sf=self.scale2,
            x_active_mask=owner.active.to(dtype=torch.int8),
            activation_clamp=10.0,
        )
        expert_count.add_(counts.to(dtype=expert_count.dtype))
        routed = routed[:rows]
        if valid_mask is not None and rows:
            routed.masked_fill_(~owner.active[:rows, None], 0)
        return routed
