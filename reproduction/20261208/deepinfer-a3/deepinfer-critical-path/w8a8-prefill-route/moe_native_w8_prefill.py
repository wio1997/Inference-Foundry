"""Native eager Prefill route for the validated 910C W8A8 model geometry."""

import torch
import torch.distributed as dist


class NativeW8Prefill:
    def __init__(self, ep_group, device, capacity):
        from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import scale_from_float_to_int64
        from deepinfer import PLATFORM

        self.ep_group = ep_group
        self.capacity = capacity
        self.forward = mega_moe
        self.pack_scale = scale_from_float_to_int64
        # MC2 and AllToAll retain their existing communication groups.
        self.group = dist.new_group(
            dist.get_process_group_ranks(ep_group),
            backend="hccl",
            pg_options=PLATFORM.get_distributed_options(),
            use_local_synchronization=True,
        )
        dist.all_reduce(torch.ones(1, dtype=torch.int32, device=device), group=self.group)
        self.buffer = get_symm_buffer_for_mega_moe(
            self.group, 384, capacity, 6, 5120, 2304,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        )
        self.activations = torch.zeros((capacity, 5120), dtype=torch.bfloat16, device=device)
        self.ids = torch.zeros((capacity, 6), dtype=torch.int32, device=device)
        self.weights = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
        self.active = torch.zeros(capacity, dtype=torch.bool, device=device)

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

    def __call__(self, hidden_states, indices, probabilities, valid_mask, expert_count):
        owner = self.owner
        rows = hidden_states.shape[0]
        if rows > owner.capacity:
            raise ValueError("Prefill rows exceed the native CP padding bound")

        # All EP ranks submit the same capacity. Padded rows participate in
        # the call with no expert assignments, including on an empty rank.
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
        if rows != owner.capacity:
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
