"""Check the CANN EP16 W8A8 receive bound with synthetic model-sized tensors."""

from datetime import timedelta
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


WORLD = 16
HIDDEN = 5120
INTERMEDIATE = 2304
EXPERTS = 384
LOCAL_EXPERTS = EXPERTS // WORLD
TOPK = 6
ROWS = 1024
INT8 = 258


def bank(device, experts, first_expert):
    expert_ids = torch.arange(first_expert, first_expert + experts, device=device)
    up = torch.zeros((experts, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    down = torch.zeros((experts, INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    up[:, 0, 0] = (expert_ids % 4 + 2).to(torch.int8)
    up[:, 0, INTERMEDIATE] = 4
    down[:, 0, 0] = (expert_ids % 3 + 2).to(torch.int8)
    scale_bits = torch.tensor(0.25, dtype=torch.float32).view(torch.int32).item()
    up_scale = torch.full((experts, 2 * INTERMEDIATE), scale_bits, dtype=torch.int64, device=device)
    down_scale = torch.full((experts, HIDDEN), scale_bits, dtype=torch.int64, device=device)
    packed_up = torch_npu.npu_format_cast(up, torch_npu.Format.FRACTAL_NZ)
    packed_down = torch_npu.npu_format_cast(down, torch_npu.Format.FRACTAL_NZ)
    packed = [list(tensor.unbind()) for tensor in (packed_up, packed_down)]
    assert all(torch_npu.get_npu_format(weight) == torch_npu.Format.FRACTAL_NZ
               for experts_by_format in packed for weight in experts_by_format)
    return (*packed, list(up_scale.unbind()), list(down_scale.unbind()))


def routing(sender, case):
    # Every active row routes to six distinct experts, including in the skewed case.
    num_experts = LOCAL_EXPERTS if case == "one-owner" else EXPERTS
    row = torch.arange(ROWS).unsqueeze(1)
    slot = torch.arange(TOPK)
    return ((sender * 23 + row * 7 + slot * 17) % num_experts).to(torch.int32)


def compare(provider, context, rank, device, routed, shared, case, senders):
    bound = senders * ROWS * TOPK
    active = torch.full((ROWS,), rank < senders, dtype=torch.bool)
    mask = active.to(device=device, dtype=torch.int8)
    host_ids = routing(rank, case)
    ids = host_ids.to(device)
    probabilities = torch.arange(1, TOPK + 1, dtype=torch.float32) / 21
    probabilities = (probabilities.expand(ROWS, -1) * active.unsqueeze(1)).to(device)
    x = torch.zeros((ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
    values = torch.tensor((0.25, 0.5, 1, 2, 4), dtype=torch.bfloat16)
    x[:, 0].copy_((values[(torch.arange(ROWS) + rank) % len(values)] * active).to(device))

    all_ids = torch.cat([routing(sender, case).flatten() for sender in range(senders)])
    histogram = torch.bincount(all_ids.to(torch.int64), minlength=EXPERTS)
    expected = histogram[rank * LOCAL_EXPERTS : (rank + 1) * LOCAL_EXPERTS]
    if case == "one-owner":
        assert expected.sum().item() == (bound if rank == 0 else 0)

    def call(max_recv):
        context.max_recv_token_num = max_recv
        print(json.dumps({"case": case, "rank": rank, "active_senders": senders,
                          "max_recv_begin": max_recv}), flush=True)
        output, counts = provider.mega_moe(
            x, ids.clone(), probabilities, routed[0], routed[1], context,
            l1_weights_sf=routed[2], l2_weights_sf=routed[3], x_active_mask=mask,
            activation_clamp=10.0, weight1_type=INT8, weight2_type=INT8,
            shared_expert_quant_out_dtype=torch.int8, shared_weight1_type=INT8,
            shared_weight2_type=INT8, shared_l1_weights=shared[0], shared_l2_weights=shared[1],
            shared_l1_weights_sf=shared[2], shared_l2_weights_sf=shared[3],
        )
        torch.npu.synchronize()
        return output.cpu()[active], counts.cpu()

    auto, auto_counts = call(0)
    bounded, bounded_counts = call(bound)
    assert torch.equal(auto_counts, expected), (rank, case, auto_counts.tolist(), expected.tolist())
    assert torch.equal(bounded_counts, expected), (rank, case, bounded_counts.tolist(), expected.tolist())
    assert torch.isfinite(auto).all() and torch.isfinite(bounded).all(), (rank, case)
    assert not active.any() or torch.count_nonzero(auto).item() > 0, (rank, case)
    assert torch.equal(auto.view(torch.int16), bounded.view(torch.int16)), (rank, case)
    return {
        "case": case, "rank": rank, "physical_rows": ROWS, "active_rows": int(active.sum()),
        "active_senders": senders, "received_rows": int(expected.sum()), "explicit_receive_limit": bound,
        "ccl_bytes": context.ccl_buffer_size, "active_outputs_bitwise_equal": True,
        "output_sha256": sha256(auto.view(torch.int16).numpy().tobytes()).hexdigest(),
        "expert_counts": bounded_counts.tolist(),
    }


def main():
    import cann_ops_transformer as provider

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--senders", type=int, nargs="+", choices=(4, 8, 12), default=[4])
    args = parser.parse_args()
    assert args.senders == sorted(set(args.senders))
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    dist.init_process_group("hccl", timeout=timedelta(seconds=240))
    assert dist.get_world_size() == WORLD
    dist.barrier(device_ids=[rank])
    # Use one communication context sized for the default upper bound in both calls.
    with torch.inference_mode():
        context = provider.get_symm_buffer_for_mega_moe(
            dist.group.WORLD, EXPERTS, ROWS, TOPK, HIDDEN, INTERMEDIATE,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        )
        routed = bank(device, LOCAL_EXPERTS, rank * LOCAL_EXPERTS)
        shared = bank(device, 1, 0)
        results = [compare(provider, context, rank, device, routed, shared, case, senders)
                   for senders in args.senders for case in ("balanced", "one-owner")]
        dist.barrier(device_ids=[rank])
        context.destroy()
    dist.destroy_process_group()
    result = Path("/probe") / f"rank-{rank:02d}.json"
    temporary = result.with_suffix(".next")
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(result)


if __name__ == "__main__":
    main()
