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
        self.fragments = 9
        self.chunk_rows = (capacity + self.fragments * 32 - 1) // (self.fragments * 32) * 32
        self.hccl_buffer_mib = 48
        self.forward = mega_moe
        self.pack_scale = scale_from_float_to_int64
        # The dedicated communicator serves an initialization collective;
        # MegaMoE requests its own symmetric payload buffer separately.
        options = PLATFORM.get_distributed_options()
        options.hccl_config = {"hccl_buffer_size": self.hccl_buffer_mib, "group_name": "deepinfer_w8_prefill"}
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
        )
        self.activations = torch.zeros((self.chunk_rows, 5120), dtype=torch.bfloat16, device=device)
        self.ids = torch.zeros((self.chunk_rows, 6), dtype=torch.int32, device=device)
        self.weights = torch.zeros((self.chunk_rows, 6), dtype=torch.float32, device=device)
        self.active = torch.zeros(self.chunk_rows, dtype=torch.int8, device=device)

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

        valid = None if valid_mask is None else valid_mask.reshape(-1).to(dtype=torch.bool)
        if valid is None:
            active = torch.ones(rows, dtype=torch.int8, device=indices.device)
            safe_ids = indices.to(dtype=torch.int32, copy=True).contiguous()
        else:
            active = valid.to(dtype=torch.int8).contiguous()
            safe_ids = torch.where(valid[:, None], indices.to(dtype=torch.int32), 0).contiguous()
        route_probs = probabilities.to(dtype=torch.float32, copy=True).contiguous()
        output = torch.empty_like(hidden_states)

        # Every EP rank enters the same collective sequence. Full chunks
        # already have the provider shape and can use the normalized inputs.
        for offset in range(0, owner.fragments * owner.chunk_rows, owner.chunk_rows):
            start = min(offset, rows)
            end = min(offset + owner.chunk_rows, rows)
            result = self._run_chunk(
                hidden_states[start:end], safe_ids[start:end], route_probs[start:end],
                active[start:end], expert_count,
            )
            if start != end:
                output[start:end].copy_(result)
        if valid is not None and rows:
            output.masked_fill_(~valid[:, None], 0)
        return output

    def _run_chunk(self, activations, ids, probabilities, active, expert_count):
        owner = self.owner
        rows = activations.shape[0]
        if rows != owner.chunk_rows:
            # Only the final partial chunk and idle participant require CANN
            # padding. Keep those buffers separate from the caller's tensors.
            for scratch, source in ((owner.activations, activations), (owner.ids, ids),
                                    (owner.weights, probabilities), (owner.active, active)):
                scratch[:rows].copy_(source)
                scratch[rows:].zero_()
            activations, ids = owner.activations, owner.ids
            probabilities, active = owner.weights, owner.active

        routed, counts = owner.forward(
            activations, ids, probabilities, self.w13, self.w2, owner.buffer,
            l1_weights_sf=self.scale13, l2_weights_sf=self.scale2,
            x_active_mask=active, activation_clamp=10.0,
        )
        expert_count.add_(counts.to(dtype=expert_count.dtype))
        return routed[:rows]
