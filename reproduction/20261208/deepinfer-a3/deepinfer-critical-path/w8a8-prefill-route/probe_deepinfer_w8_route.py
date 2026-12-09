"""Compare DeepInfer's W8A8 routed experts with native CANN MegaMoE."""

from collections import Counter
from datetime import timedelta
import json
import os
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
import torch_npu

from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K, route


def checkpoint_banks(rank, device, prepare, quant_type):
    up = torch.zeros((LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    down = torch.zeros((LOCAL_EXPERTS, HIDDEN, INTERMEDIATE), dtype=torch.int8, device=device)
    experts = torch.arange(LOCAL_EXPERTS, device=device) + rank * LOCAL_EXPERTS
    up[:, 0, 0] = (experts % 4 + 2).to(torch.int8)
    up[:, INTERMEDIATE, 0] = 4
    down[:, 0, 0] = 4
    up_scale = torch.full((LOCAL_EXPERTS, 2 * INTERMEDIATE, 1), 0.25, device=device)
    down_scale = torch.full((LOCAL_EXPERTS, HIDDEN, 1), 0.25, device=device)
    return prepare(up, down, up_scale, down_scale, quant_type, params_dtype=torch.bfloat16)


def routed_inputs(rank, rows, world, mixed):
    if mixed and rank // 4 == 3:
        ids, active = route(rank, 1, world, LOCAL_EXPERTS)
        return ids, torch.zeros_like(active)
    local_rows = 5 if mixed and rank // 4 == 1 else rows
    return route(rank, local_rows, world, LOCAL_EXPERTS)


def shared_expert_counts(world, rank, rows, mixed):
    counts = Counter()
    for sender in range(world):
        ids, active = routed_inputs(sender, rows, world, mixed)
        counts.update(ids[active].flatten().tolist())
    return [counts[e] for e in range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)]


def compare(reference, native, rank, world, device, rows, *, mixed=False, prefill=False):
    ids_cpu, active_cpu = routed_inputs(rank, rows, world, mixed)
    local_rows = len(ids_cpu)
    ids = ids_cpu.to(device)
    active = active_cpu.to(device)
    weights = (torch.arange(1, TOP_K + 1, dtype=torch.float32) / 21).to(device)
    probs = (weights[None] * active[:, None]).contiguous()
    x = torch.zeros((local_rows, HIDDEN), dtype=torch.bfloat16, device=device)
    expected_counts = shared_expert_counts(world, rank, rows, mixed)

    def set_inputs(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16))
        selected = values[(torch.arange(local_rows) + rank + offset) % len(values)]
        x[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids_cpu % 4 + 2) * 0.25).clamp(max=10.0)
        up = selected.clamp(max=10.0)
        return (torch.nn.functional.silu(gate) * up[:, None] * weights.cpu()).sum(1)

    def check(old, new, expected):
        error = None
        try:
            for result, counts in (old, new):
                assert counts.cpu().reshape(-1).tolist() == expected_counts, "Expert count mismatch"
                output = result.cpu().float()
                assert torch.count_nonzero(output[active_cpu, 1:]).item() == 0, "Unexpected output channels"
                torch.testing.assert_close(output[active_cpu, 0], expected[active_cpu], rtol=0.045, atol=0.04)
            torch.testing.assert_close(new[0][active].float(), old[0][active].float(), rtol=0.045, atol=0.04)
        except AssertionError as exc:
            error = str(exc)
        failed = torch.tensor([error is not None], dtype=torch.int32, device=device)
        dist.all_reduce(failed)
        if failed.item():
            raise AssertionError(error or "A peer rejected the W8A8 route")
        delta = (new[0][active].float() - old[0][active].float()).abs()
        return float(delta.max()) if delta.numel() else 0.0

    expected = set_inputs(0)
    eager = check(reference(x, ids, probs, active), native(x, ids, probs, active), expected)
    if prefill:
        expected = set_inputs(1)
        changed_inputs_error = check(reference(x, ids, probs, active), native(x, ids, probs, active), expected)
        operations = (reference, native)
        host_ms = [[], []]
        stream_ms = [[], []]
        repetitions = 4
        for arm in (0, 1, 1, 0):
            dist.barrier()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            host_start = perf_counter()
            start.record()
            for _ in range(repetitions):
                operations[arm](x, ids, probs, active)
            end.record()
            end.synchronize()
            host_ms[arm].append(1000 * (perf_counter() - host_start) / repetitions)
            stream_ms[arm].append(start.elapsed_time(end) / repetitions)
        return {"rank": rank, "rows": rows, "active": int(active_cpu.sum()), "received": sum(expected_counts),
                "matched_expert_counts": True, "eager_max_abs": eager, "eager_changed_inputs_max_abs": changed_inputs_error,
                "reference_host_samples_ms": host_ms[0], "native_host_samples_ms": host_ms[1],
                "reference_stream_samples_ms": stream_ms[0], "native_stream_samples_ms": stream_ms[1],
                "reference_host_median_ms": median(host_ms[0]), "native_host_median_ms": median(host_ms[1])}

    graphs = []
    for operation in (reference, native):
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            operation(x, ids, probs, active)
        stream.synchronize()
        dist.barrier()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = operation(x, ids, probs, active)
        torch.npu.current_stream().wait_stream(stream)
        graphs.append((graph, output))

    replay = []
    for version in (1, 2, 3, 4):
        expected = set_inputs(version)
        for graph, _ in graphs:
            graph.replay()
        torch.npu.synchronize()
        replay.append(check(graphs[0][1], graphs[1][1], expected))
    timings = [[], []]
    for index in (0, 1, 1, 0):
        graph = graphs[index][0]
        dist.barrier()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(16):
            graph.replay()
        end.record()
        end.synchronize()
        timings[index].append(start.elapsed_time(end) / 16)
    return {"rank": rank, "rows": rows, "local_rows": local_rows, "mixed_dispatch": mixed,
            "active": int(active_cpu.sum()), "received": sum(expected_counts),
            "eager_max_abs": eager, "graph_max_abs": replay, "matched_expert_counts": True,
            "reference_graph_samples_ms": timings[0], "native_graph_samples_ms": timings[1],
            "reference_graph_median_ms": median(timings[0]), "native_graph_median_ms": median(timings[1])}


@torch.inference_mode()
def main():
    from deepinfer.ascend_910c.extensions.bootstrap import load_runtime
    from deepinfer.ascend_910c.extensions.custom_ops import load_custom_ops

    load_runtime()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    import vllm_ascend.ops  # noqa: F401
    load_custom_ops()
    assert hasattr(torch.ops._C_ascend, "npu_dequant_swiglu_quant")
    from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import get_symm_buffer_for_mega_moe, mega_moe
    from deepinfer.ascend_910c.ops.moe_community import CommunityMoE
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
        AscendW8A8DynamicFusedMoEMethod, scale_from_float_to_int64,
    )
    from vllm_ascend.quantization.quant_type import QuantType

    torch.set_num_threads(1)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    world = dist.get_world_size()
    assert world in (4, 16) and world == int(os.environ["TASK18_W8_WORLD"])
    mode = os.environ.get("TASK18_W8_DISPATCH", "uniform")
    if mode not in ("uniform", "mixed", "prefill") or (mode != "uniform" and world != 16):
        raise ValueError("Mixed Decode and Prefill fixtures model four DP groups of four ranks")
    mixed = mode == "mixed"
    prefill = mode == "prefill"
    ranks = list(range(world))
    mc2 = dist.new_group(ranks)
    fused_ep = dist.new_group(ranks)
    local = [dist.new_group([member]) for member in ranks][rank]
    cp_size = world // 4
    if cp_size == 1:
        dp, cp = dist.group.WORLD, local
    else:
        cp = [dist.new_group(ranks[offset:offset + cp_size])
              for offset in range(0, world, cp_size)][rank // cp_size]
        dp = [dist.new_group(ranks[offset::cp_size]) for offset in range(cp_size)][rank % cp_size]
    for group in (dist.group.WORLD, mc2, fused_ep):
        ready = torch.ones(1, dtype=torch.int32, device=device)
        dist.all_reduce(ready, group=group)
        assert ready.item() == world

    w13, w2, w13_scale_bf16, w13_scale, w2_scale = checkpoint_banks(
        rank, device, AscendW8A8DynamicFusedMoEMethod.prepare_stacked_weights, QuantType.W8A8,
    )
    capacity = 2048 if prefill else 20
    stock = CommunityMoE(ep_group=dist.group.WORLD, mc2_group=mc2, local_group=local,
                         dp_group=dp, cp_group=cp, prefill_capacity=capacity, decode_capacity=20,
                         w13_weight=w13, w2_weight=w2, num_experts=world * LOCAL_EXPERTS,
                         num_logical_experts=world * LOCAL_EXPERTS, top_k=TOP_K, swiglu_limit=10.0,
                         w13_scale=w13_scale, w13_scale_bf16=w13_scale_bf16, w2_scale=w2_scale, quant_type="w8a8")

    if prefill and stock.alltoall_comm is None:
        raise ValueError("The comparison would not exercise the production Prefill AllToAll route")

    def reference(hidden, ids, probs, active):
        counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        carrier = stock.dispatch(hidden, ids, probs, active, counts, is_prompt=prefill, do_cpu_sync=prefill)
        return stock.combine(stock.routed_experts_forward(carrier), carrier), counts

    context = get_symm_buffer_for_mega_moe(fused_ep, world * LOCAL_EXPERTS, capacity, TOP_K, HIDDEN,
                                           INTERMEDIATE, dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8)
    pack1 = scale_from_float_to_int64(w13_scale).reshape(LOCAL_EXPERTS, 2 * INTERMEDIATE)
    pack2 = scale_from_float_to_int64(w2_scale).reshape(LOCAL_EXPERTS, HIDDEN)
    bank1, bank2 = list(w13.unbind()), list(w2.unbind())
    scale1, scale2 = list(pack1.unbind()), list(pack2.unbind())

    def native(hidden, ids, probs, active):
        selected = torch.where(active[:, None], ids, 0)
        rows = len(hidden)
        if mixed and rows < 20:
            def dispatch_shape(value):
                padded = value.new_zeros((20, *value.shape[1:]))
                padded[:rows].copy_(value)
                return padded

            hidden, selected, probs, active = map(dispatch_shape, (hidden, selected, probs, active))
        output, counts = mega_moe(hidden, selected, probs, bank1, bank2, context,
                                 l1_weights_sf=scale1, l2_weights_sf=scale2,
                                 x_active_mask=active.to(torch.int8), activation_clamp=10.0)
        return output[:rows], counts

    try:
        shape_table = {"uniform": (5, 20), "mixed": (20,), "prefill": (512, 2048)}
        for rows in shape_table[mode]:
            result = compare(reference, native, rank, world, device, rows, mixed=mixed, prefill=prefill)
            result.update(ep=world, dp=4, cp=cp_size, phase=("prefill" if prefill else "decode"))
            print(json.dumps(result), flush=True)
        dist.barrier()
    finally:
        context.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
