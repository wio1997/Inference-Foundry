"""Compare production W8A8 MC2 and xLLM-style native MegaMoE Decode graphs."""

from collections import Counter
from datetime import timedelta
import json
import os
from statistics import median

import torch
import torch.distributed as dist
import torch_npu

from moe_native_w8_prefill import NativeW8Prefill
from probe_deepinfer_w8_prefill_memory_bounded import checkpoint_banks
from probe_xllm_fused_ep import HIDDEN, LOCAL_EXPERTS, TOP_K, route


def capture(operation):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        operation()
    stream.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = operation()
    torch.npu.current_stream().wait_stream(stream)
    return graph, output


def verify(old, new, active, expected_counts, expected):
    error = None
    try:
        for output, counts in (old, new):
            assert counts.cpu().reshape(-1).tolist() == expected_counts, "Incorrect routed expert counts"
            actual = output.cpu().float()
            assert torch.count_nonzero(actual[~active]).item() == 0
            assert torch.count_nonzero(actual[:, 1:]).item() == 0
            torch.testing.assert_close(actual[:, 0], expected, rtol=0.045, atol=0.04)
        torch.testing.assert_close(old[0].float(), new[0].float(), rtol=0.045, atol=0.04)
    except AssertionError as exc:
        error = str(exc)
    failures = torch.tensor([error is not None], dtype=torch.int32, device=old[0].device)
    dist.all_reduce(failures)
    if failures.item():
        raise AssertionError(error or "A peer rejected the numeric comparison")
    return (new[0].float() - old[0].float()).abs().max().item()


def case(stock, native, rank, world, device, rows):
    ids, active = route(rank, rows, world)
    weights = torch.arange(1, TOP_K + 1, dtype=torch.float32)[None, :] / 21
    counts = Counter()
    for sender in range(world):
        peer_ids, peer_active = route(sender, rows, world)
        counts.update(peer_ids[peer_active].flatten().tolist())
    expect_counts = [counts[rank * LOCAL_EXPERTS + k] for k in range(LOCAL_EXPERTS)]
    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    device_ids, device_mask = ids.to(device), active.to(device)
    probs = (weights * active[:, None]).contiguous().to(device)

    def set_inputs(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16))
        selected = values[(torch.arange(rows) + rank + offset) % len(values)]
        x[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids % 4 + 2) * 0.25).clamp(max=10)
        return (torch.nn.functional.silu(gate) * selected[:, None].clamp(max=10) * weights).sum(1) * active

    def reference():
        tally = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        carrier = stock.dispatch(x, device_ids, probs, device_mask, tally, is_prompt=False, do_cpu_sync=False)
        out = stock.combine(stock.routed_experts_forward(carrier), carrier)
        return torch.where(device_mask[:, None], out, 0), tally

    def candidate():
        tally = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        out = native(x, device_ids, probs, device_mask, tally)
        return torch.where(device_mask[:, None], out, 0), tally

    expected = set_inputs(0)
    eager_error = verify(reference(), candidate(), active, expect_counts, expected)
    graphs = [capture(operation) for operation in (reference, candidate)]
    errors = []
    for offset in (1, 2, 4):
        expected = set_inputs(offset)
        for graph, _ in graphs:
            graph.replay()
            torch.npu.synchronize()
        errors.append(verify(graphs[0][1], graphs[1][1], active, expect_counts, expected))
    timing = [[], []]
    rounds = 16
    for index in (0, 1, 1, 0):
        dist.barrier()
        torch.npu.synchronize()
        first = torch.npu.Event(enable_timing=True)
        last = torch.npu.Event(enable_timing=True)
        first.record()
        for _ in range(rounds):
            graphs[index][0].replay()
        last.record()
        last.synchronize()
        timing[index].append(first.elapsed_time(last) / rounds)
    return {
        "rank": rank, "rows": rows, "active_rows": int(active.sum()), "received": sum(expect_counts),
        "eager_max_abs": eager_error, "graph_max_abs": errors, "counts_match": True,
        "stream_ms": [median(times) for times in timing], "abba_stream_ms": timing,
    }


@torch.inference_mode()
def main():
    from deepinfer.ascend_910c.extensions.bootstrap import load_runtime
    from deepinfer.ascend_910c.extensions.custom_ops import load_custom_ops

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    load_runtime()
    import vllm_ascend.ops  # noqa: F401
    load_custom_ops()
    from deepinfer.ascend_910c.ops.moe_community import CommunityMoE
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
    from vllm_ascend.quantization.quant_type import QuantType
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    world = dist.get_world_size()
    assert world == 16
    device = torch.device("npu", rank)
    ranks = list(range(world))
    mc2 = dist.new_group(ranks)
    local = [dist.new_group([r]) for r in ranks][rank]
    cp = [dist.new_group(ranks[o:o + 4]) for o in range(0, world, 4)][rank // 4]
    dp = [dist.new_group(ranks[o::4]) for o in range(4)][rank % 4]
    for group in (dist.group.WORLD, mc2):
        ready = torch.ones(1, dtype=torch.int32, device=device)
        dist.all_reduce(ready, group=group)
        assert ready.item() == world

    up, down, scale_bf16, up_scale, down_scale = checkpoint_banks(
        rank, device, AscendW8A8DynamicFusedMoEMethod.prepare_stacked_weights, QuantType.W8A8,
    )
    stock = CommunityMoE(
        ep_group=dist.group.WORLD, mc2_group=mc2, local_group=local, dp_group=dp, cp_group=cp,
        prefill_capacity=2080, decode_capacity=20, w13_weight=up, w2_weight=down,
        num_experts=world * LOCAL_EXPERTS, num_logical_experts=world * LOCAL_EXPERTS,
        top_k=TOP_K, swiglu_limit=10.0, w13_scale=up_scale,
        w13_scale_bf16=scale_bf16, w2_scale=down_scale, quant_type="w8a8",
    )
    assert not stock.needs_chunking(is_prompt=False, do_cpu_sync=False)
    owner = NativeW8Prefill(dist.group.WORLD, device, 20, max_receive=20 * world * TOP_K)
    assert owner.fragments == 1 and owner.chunk_rows == 32
    try:
        native = owner.make_layer(up, down, up_scale, down_scale)
        for rows in (5, 10, 15, 20):
            print(json.dumps(case(stock, native, rank, world, device, rows)), flush=True)
    finally:
        owner.close()
    print(json.dumps({"rank": rank, "context_released": True}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
