"""Screen the pinned SGLang image's native W8A8 MegaMoE on four 910C ranks."""

import argparse
from collections import Counter
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K, route, weights
from xllm_fused_ep_layout import fused_scale_bits


CLAMP = 10.0
MAX_ROWS = 128


def shared_weights(device):
    up = torch.zeros((HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    down = torch.zeros((INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    up[0, 0] = up[0, INTERMEDIATE] = down[0, 0] = 4
    return {
        "shared_l1_weights": [torch_npu.npu_format_cast(up, 29)],
        "shared_l2_weights": [torch_npu.npu_format_cast(down, 29)],
        "shared_l1_weights_sf": [fused_scale_bits(torch.full((2 * INTERMEDIATE,), 0.25, device=device))],
        "shared_l2_weights_sf": [fused_scale_bits(torch.full((HIDDEN,), 0.25, device=device))],
    }


def check_geometry(mega_moe, context, rank, world, device, rows, banks, shared, *, capture_graph,
                   zero_senders=False):
    local_experts = len(banks[0])
    def sender_rows(sender):
        return 0 if zero_senders and sender % 4 == 0 else rows

    ids, active = route(rank, sender_rows(rank), world, local_experts)
    histogram = Counter()
    for sender in range(world):
        sender_ids, sender_active = route(sender, sender_rows(sender), world, local_experts)
        histogram.update(sender_ids[sender_active].flatten().tolist())
    owned = range(rank * local_experts, (rank + 1) * local_experts)
    expected_counts = [histogram[expert] for expert in owned]
    probabilities = torch.arange(1, TOP_K + 1, dtype=torch.float32) / sum(range(1, TOP_K + 1))
    routed_probabilities = (probabilities[None] * active[:, None]).to(device)
    live = active.to(device=device, dtype=torch.int8)
    indices = ids.to(device)
    tokens = torch.zeros((len(active), HIDDEN), dtype=torch.bfloat16, device=device)
    w1, w2, s1, s2 = banks

    def set_input(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16), dtype=torch.float32)
        selected = values[(torch.arange(len(active)) + rank + offset) % len(values)]
        tokens[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids % 4 + 2) * 0.25).clamp(max=CLAMP)
        up = selected.clamp(max=CLAMP)
        output = (torch.nn.functional.silu(gate) * up[:, None] * probabilities).sum(dim=1)
        if shared:
            output += torch.nn.functional.silu(up) * up
        return output * active

    def forward():
        result, counts = mega_moe(
            tokens, indices.clone(), routed_probabilities, w1, w2, context,
            l1_weights_sf=s1, l2_weights_sf=s2, x_active_mask=live,
            activation_clamp=CLAMP, **shared,
        )
        return result, counts

    def check(result, counts, expected):
        output = result.cpu().float()
        error = None
        try:
            assert counts.cpu().reshape(-1).tolist() == expected_counts, "Physical expert counts differ"
            assert torch.count_nonzero(output[active, 1:]).item() == 0, "Unexpected nonzero output channels"
            torch.testing.assert_close(output[active, 0], expected[active], rtol=0.045, atol=0.04)
        except AssertionError as exc:
            error = str(exc)
        failed = torch.tensor([error is not None], dtype=torch.int32, device=device)
        dist.all_reduce(failed)
        if int(failed.item()):
            raise AssertionError(error or "Another EP rank failed the reference check")
        return float((output[active, 0] - expected[active]).abs().max()) if active.any() else 0.0

    if zero_senders:
        from sglang_mega_moe_routed import RoutedExperts

        routed_counts = []

        def record_route(*args, **kwargs):
            result, counts = mega_moe(*args, **kwargs)
            routed_counts[:] = [counts]
            return result, counts

        adapter = RoutedExperts(record_route, context, banks)
        topk = SimpleNamespace(topk_ids=indices, topk_weights=routed_probabilities)

        def forward():
            result = adapter(tokens, topk, dispatch_rows=rows)
            return result, routed_counts[0]

    expected = set_input(0)
    dist.barrier()
    eager_error = check(*forward(), expected)
    errors = []
    if capture_graph:
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward()
        stream.synchronize()
        dist.barrier()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result, counts = forward()
        torch.npu.current_stream().wait_stream(stream)
        for offset in (1, 2, 3, 4):
            expected = set_input(offset)
            graph.replay()
            torch.npu.synchronize()
            errors.append(check(result, counts, expected))
    return {
        "rank": rank, "world": world, "rows": rows, "local_experts": local_experts,
        "active_rows": int(active.sum()), "shared_expert": bool(shared),
        "expert_counts_match": True, "eager_max_abs": eager_error, "replay_max_abs": errors,
        "local_input_rows": len(active), "received_routes": sum(expected_counts),
        "zero_senders": zero_senders, "physical_dispatch_rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, choices=(4, 16), default=4)
    parser.add_argument("--local-experts", type=int, choices=(24, 25), default=LOCAL_EXPERTS)
    parser.add_argument("--routed-only", action="store_true")
    parser.add_argument("--prefill", action="store_true", help="also check 2048 rows without graph capture")
    parser.add_argument("--zero-senders", action="store_true", help="also exercise empty local graph inputs")
    parser.add_argument("--empty-only", action="store_true", help="run only the mixed empty-sender check")
    args = parser.parse_args()
    if args.empty_only and not args.zero_senders:
        parser.error("--empty-only requires --zero-senders")
    if args.zero_senders and not args.routed_only:
        parser.error("--zero-senders requires --routed-only")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    assert torch.npu.get_device_name(rank).startswith("Ascend910_93")
    from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import get_symm_buffer_for_mega_moe, mega_moe

    dist.init_process_group("hccl")
    world = dist.get_world_size()
    assert world == args.world
    device = torch.device("npu", rank)
    torch.npu.config.allow_internal_format = True
    # ProcessGroupHCCL creates its native communicator on the first collective.
    initialized = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(initialized)
    total = int(initialized.item())
    assert total == world
    print(json.dumps({"rank": rank, "hccl_all_reduce_total": total}), flush=True)
    context = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, world * args.local_experts, 2048 if args.prefill else MAX_ROWS,
        TOP_K, HIDDEN, INTERMEDIATE,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
    )
    try:
        with torch.inference_mode():
            up, down, scale1, scale2 = weights(rank, device, nz=True, local_experts=args.local_experts)
            banks = (
                list(up.unbind()), list(down.unbind()),
                list(scale1.reshape(args.local_experts, 2 * INTERMEDIATE).unbind()),
                list(scale2.reshape(args.local_experts, HIDDEN).unbind()),
            )
            if not args.empty_only:
                modes = ({},) if args.routed_only else ({}, shared_weights(device))
                row_counts = (5, 20, 2048) if args.prefill else (5, 20)
                for extra in modes:
                    for rows in row_counts:
                        result = check_geometry(mega_moe, context, rank, world, device, rows, banks, extra,
                                                capture_graph=rows != 2048)
                        print(json.dumps(result), flush=True)
            if args.zero_senders:
                for rows in (5, 20):
                    result = check_geometry(mega_moe, context, rank, world, device, rows, banks, {},
                                            capture_graph=True, zero_senders=True)
                    print(json.dumps(result), flush=True)
        dist.barrier()
    finally:
        context.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
