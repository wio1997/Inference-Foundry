"""Compare WoB projection and row reduction on the serving TP4 geometry."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open


WEIGHT = "layers.20.attn.wo_b.weight"
WORLD = 16
TP = 4
ROWS, WIDTH, LOCAL_K = 128, 5120, 2048


def load_weight(root, rank, device, weight_name=WEIGHT):
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_bytes())
    with safe_open(root / index["weight_map"][weight_name], framework="pt", device="cpu") as source:
        full = source.get_slice(weight_name)
        assert full.get_shape() == [WIDTH, LOCAL_K * TP]
        local = full[:, rank * LOCAL_K:(rank + 1) * LOCAL_K].contiguous()
    assert local.dtype == torch.bfloat16
    return local.to(device), sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()


def inspect(method, reference):
    repetitions = [method().cpu() for _ in range(12)]
    first = repetitions[0]
    assert first.dtype == reference.dtype and first.shape == reference.shape
    errors = (first.float() - reference.float()).abs()
    assert torch.isfinite(errors).all()
    samples = []
    for _ in range(3):
        torch.npu.synchronize()
        start = perf_counter()
        for _ in range(40):
            method()
        torch.npu.synchronize()
        samples.append((perf_counter() - start) * 1000 / 40)
    return {
        "shape": list(first.shape),
        "different_vs_all_reduce": int((first != reference).sum()),
        "max_abs_vs_all_reduce": float(errors.max()),
        "mean_abs_vs_all_reduce": float(errors.mean()),
        "repeats": len(repetitions),
        "different_repeat_count": sum(not torch.equal(first, value) for value in repetitions[1:]),
        "median_ms_for_40_call_batches": median(samples),
        "ms_per_call_samples": samples,
    }


def verify_graph(weight, group, rank, device):
    """Check actual padded target Verify shape and input refresh on graph replay."""
    inputs = [
        torch.randn(20, LOCAL_K, generator=torch.Generator().manual_seed(910200 + 2 * rank + case))
        .to(torch.bfloat16).to(device)
        for case in range(2)
    ]
    active = inputs[0].clone()
    generator = torch.npu.Stream()

    def projection(value):
        out = F.linear(value, weight)
        dist.all_reduce(out, group=group)
        return out

    generator.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(generator):
        expected = [projection(x) for x in inputs]
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=generator):
        output = projection(active)

    records = []
    for index, (value, reference) in enumerate(zip(inputs, expected)):
        active.copy_(value)
        graph.replay()
        previous = output.cpu()
        expected_cpu = reference.cpu()
        for _ in range(3):
            graph.replay()
            assert torch.equal(previous, output.cpu())
        torch.npu.synchronize()
        started = perf_counter()
        for _ in range(40):
            graph.replay()
        torch.npu.synchronize()
        replay_ms = (perf_counter() - started) * 1000 / 40
        error = (previous.float() - expected_cpu.float()).abs()
        records.append({"input": index, "different_vs_eager": int((previous != expected_cpu).sum()),
                        "maximum_abs_error": float(error.max()), "replays": 44,
                        "ms_per_replay": replay_ms,
                        "output_sha256": sha256(previous.view(torch.uint8).numpy().tobytes()).hexdigest()})
    assert records[0]["output_sha256"] != records[1]["output_sha256"]
    return records


@torch.inference_mode()
def run(model, output, aicpu_group=False, aicpu_buffer_mib=None, target_verify_graph=False):
    rank = int(os.environ["RANK"])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=80))
    assert dist.get_world_size() == WORLD
    options = None
    if aicpu_group:
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        # The serving image's hccl_types.h defines 2 as AI_CPU.
        config = {"hccl_op_expansion_mode": 2}
        if aicpu_buffer_mib is not None:
            config["hccl_buffer_size"] = aicpu_buffer_mib
        options.hccl_config = config
    for start in range(0, WORLD, TP):
        group = dist.new_group(list(range(start, start + TP)), backend="hccl", pg_options=options)
        if start <= rank < start + TP:
            attention_group = group

    local = rank % TP
    weight, weight_sha256 = load_weight(model, local, device)
    if target_verify_graph:
        records = verify_graph(weight, attention_group, rank, device)
        receipt = {"rank": rank, "capture_input": [20, LOCAL_K], "capture_output": [20, WIDTH],
                   "weight_sha256": weight_sha256, "aicpu_group_buffer_mib": aicpu_buffer_mib,
                   "recorded_replays": records}
        (output / f"rank-{rank:02}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        dist.destroy_process_group()
        return
    input_cpu = torch.randn(ROWS, LOCAL_K, generator=torch.Generator().manual_seed(91020 + rank))
    value = input_cpu.to(torch.bfloat16).to(device)
    result = torch.empty((ROWS // TP, WIDTH), dtype=torch.bfloat16, device=device)
    offset = local * (ROWS // TP)

    def baseline():
        full = F.linear(value, weight)
        dist.all_reduce(full, group=attention_group)
        shard = torch.empty_like(result)
        shard.copy_(full.narrow(0, offset, result.shape[0]))
        return shard

    def separate():
        shard = torch.empty_like(result)
        dist.reduce_scatter_tensor(shard, F.linear(value, weight), group=attention_group)
        return shard

    def fused():
        return torch_npu.npu_mm_reduce_scatter_base(
            value, weight.t(), communicator, TP, reduce_op="sum"
        )

    destination = output / f"rank-{rank:02}.json"
    receipt = {"rank": rank, "input": [ROWS, LOCAL_K], "weight_sha256": weight_sha256,
               "hccl_deterministic": os.environ.get("HCCL_DETERMINISTIC"),
               "hccl_process_expansion": os.environ.get("HCCL_OP_EXPANSION_MODE"),
               "hccl_group_expansion": "AI_CPU" if aicpu_group else None,
               "hccl_group_buffer_mib": aicpu_buffer_mib,
               "output_width": WIDTH, "weight": WEIGHT}

    def save():
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(destination)

    reference = baseline().cpu()
    for _ in range(4):
        baseline()
        separate()
    receipt["all_reduce_then_shard"] = inspect(baseline, reference)
    receipt["reduce_scatter"] = inspect(separate, reference)
    save()
    backend = attention_group._get_backend(device)
    communicator = backend.get_hccl_comm_name(local)
    try:
        for _ in range(4):
            fused()
        torch.npu.synchronize()
        receipt["matmul_reduce_scatter"] = inspect(fused, reference)
    except (RuntimeError, AttributeError) as error:
        receipt["matmul_reduce_scatter_error"] = str(error).splitlines()[0]
    save()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--aicpu-group", action="store_true")
    parser.add_argument("--aicpu-buffer-mib", type=int)
    parser.add_argument("--target-verify-graph", action="store_true")
    args = parser.parse_args()
    if args.aicpu_buffer_mib is not None and (not args.aicpu_group or args.aicpu_buffer_mib <= 0):
        parser.error("--aicpu-buffer-mib requires --aicpu-group and a positive size")
    if args.target_verify_graph and not args.aicpu_group:
        parser.error("--target-verify-graph requires --aicpu-group")
    run(args.model, args.output, args.aicpu_group, args.aicpu_buffer_mib, args.target_verify_graph)
