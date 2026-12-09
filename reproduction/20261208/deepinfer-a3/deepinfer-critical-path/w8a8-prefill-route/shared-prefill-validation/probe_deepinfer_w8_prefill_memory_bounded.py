"""Compare the padded native W8A8 Prefill adapter with the community route."""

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
    local_rows = max(1, rows // 4) if mixed and rank // 4 == 1 else rows
    return route(rank, local_rows, world, LOCAL_EXPERTS)


def shared_expert_counts(world, rank, rows, mixed):
    counts = Counter()
    for sender in range(world):
        ids, active = routed_inputs(sender, rows, world, mixed)
        counts.update(ids[active].flatten().tolist())
    return [counts[e] for e in range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)]


def compare(reference, native, rank, world, device, rows, shared_reference):
    ids_cpu, active_cpu = routed_inputs(rank, rows, world, True)
    local_rows = len(ids_cpu)
    ids = ids_cpu.to(device)
    active = active_cpu.to(device)
    weights = (torch.arange(1, TOP_K + 1, dtype=torch.float32) / 21).to(device)
    probs = (weights[None] * active[:, None]).contiguous()
    x = torch.zeros((local_rows, HIDDEN), dtype=torch.bfloat16, device=device)
    expected_counts = shared_expert_counts(world, rank, rows, True)

    def set_inputs(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16))
        selected = values[(torch.arange(local_rows) + rank + offset) % len(values)]
        x[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids_cpu % 4 + 2) * 0.25).clamp(max=10.0)
        up = selected.clamp(max=10.0)
        routed = (torch.nn.functional.silu(gate) * up[:, None] * weights.cpu()).sum(1)
        return routed + shared_reference(x).cpu().float()[:,0]

    def check(old, new, expected):
        error = None
        try:
            for result, counts in (old, new):
                assert counts.cpu().reshape(-1).tolist() == expected_counts, "Expert count mismatch"
                output = result.cpu().float()
                assert torch.count_nonzero(output[active_cpu, 1:]).item() == 0, "Unexpected output channels"
                assert torch.count_nonzero(output[~active_cpu]).item() == 0, "A masked row received shared output"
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
    from moe_native_w8_prefill import NativeW8Prefill
    from deepinfer.ascend_910c.ops.tensor import prepare_w8a8_weight, w8a8_linear
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
        AscendW8A8DynamicFusedMoEMethod,
    )
    from vllm_ascend.quantization.quant_type import QuantType

    torch.set_num_threads(1)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    world = dist.get_world_size()
    assert world in (4, 16) and world == int(os.environ["TASK18_W8_WORLD"])
    if world != 16 or os.environ.get("TASK18_W8_DISPATCH") != "prefill":
        raise ValueError("The adapter probe requires the EP16 Prefill geometry")
    cp_size = world // 4
    ready = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(ready)
    assert ready.item() == world

    w13, w2, _, w13_scale, w2_scale = checkpoint_banks(
        rank, device, AscendW8A8DynamicFusedMoEMethod.prepare_stacked_weights, QuantType.W8A8,
    )
    capacity = 2080
    # Independent shared branch replicates the DeepInfer W8A8
    # prepare/projection/SwiGLU/projection contract. No extra quantization
    # format change is hidden inside the comparison.
    up_raw = torch.zeros((2 * INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    down_raw = torch.zeros((HIDDEN, INTERMEDIATE), dtype=torch.int8, device=device)
    up_raw[0, 0] = 3
    up_raw[INTERMEDIATE, 0] = 4
    down_raw[0, 0] = 4
    up_scale = torch.full((2 * INTERMEDIATE,), 0.25, dtype=torch.float32, device=device)
    down_scale = torch.full((HIDDEN,), 0.25, dtype=torch.float32, device=device)
    shared_up, sf_up = prepare_w8a8_weight(up_raw, up_scale)
    shared_down, sf_down = prepare_w8a8_weight(down_raw, down_scale)

    def shared_reference(x):
        a = w8a8_linear(x, shared_up, sf_up)
        h = DeviceOperator.clipped_swiglu(a, swiglu_limit=10.0, swiglu_alpha=1.0, swiglu_beta=0.0)
        return w8a8_linear(h, shared_down, sf_down)

    torch.npu.synchronize()
    free_before, total = torch.npu.mem_get_info()
    allocated_before = torch.npu.memory_allocated()
    owner = NativeW8Prefill(dist.group.WORLD, device, capacity)
    torch.npu.synchronize()
    free_after, _ = torch.npu.mem_get_info()
    allocated_after = torch.npu.memory_allocated()
    print(json.dumps({"diagnostic": "resident-context", "rank": rank,
                      "physical_dispatch_rows": owner.chunk_rows, "hccl_buffer_mib": owner.hccl_buffer_mib, "native_fragments": owner.fragments,
                      "total_bytes": total, "device_used_delta_bytes": free_before - free_after,
                      "torch_allocated_delta_bytes": allocated_after - allocated_before}), flush=True)
    separate = owner.make_layer(w13, w2, w13_scale, w2_scale)
    layer = owner.make_layer(w13, w2, w13_scale, w2_scale)
    layer.shared = dict(
        shared_l1_weights=[shared_up.mT], shared_l2_weights=[shared_down.mT],
        shared_l1_weights_sf=[owner.pack_scale(sf_up).view(-1)],
        shared_l2_weights_sf=[owner.pack_scale(sf_down).view(-1)],
        shared_weight1_type=258, shared_weight2_type=258,
        shared_expert_quant_out_dtype=torch.int8,
    )

    def reference(hidden, ids, probs, active):
        counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        routed = separate(hidden, ids, probs, active, counts)
        combined = (routed + shared_reference(hidden)).masked_fill_(~active[:, None], 0)
        return combined, counts

    def native(hidden, ids, probs, active):
        counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        return layer(hidden, ids, probs, active, counts), counts

    try:
        for rows in (512, 2048, 2054):
            result = compare(reference, native, rank, world, device, rows, shared_reference)
            result.update(ep=world, dp=4, cp=cp_size, phase="prefill", context_capacity=capacity,
                          physical_dispatch_rows=owner.chunk_rows, hccl_buffer_mib=owner.hccl_buffer_mib,
                          native_fragments=owner.fragments,
                          local_rows=len(routed_inputs(rank, rows, world, True)[0]))
            print(json.dumps(result), flush=True)
        ids_cpu, active_cpu = routed_inputs(rank, 2054, world, True)
        ids = ids_cpu.to(device)
        active = active_cpu.to(device)
        x = torch.zeros((len(ids_cpu), HIDDEN), dtype=torch.bfloat16, device=device)
        weights = active[:, None].float().expand(-1, TOP_K).contiguous()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        base_allocated = torch.npu.memory_allocated()
        routed, counts = native(x, ids, weights, active)
        torch.npu.synchronize()
        print(json.dumps({"diagnostic": "native-only-peak", "rank": rank,
                          "local_rows": len(ids_cpu), "native_peak_torch_delta_bytes":
                              torch.npu.max_memory_allocated() - base_allocated}), flush=True)
        del routed, counts
        print(json.dumps({"close_marker": "before-context-close", "rank": rank}), flush=True)
    finally:
        owner.close()
        print(json.dumps({"close_marker": "native-context-released", "rank": rank}), flush=True)
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
