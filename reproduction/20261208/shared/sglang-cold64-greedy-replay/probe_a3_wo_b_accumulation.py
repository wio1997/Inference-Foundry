"""Measure FP32-wire WoB reduction on a TP4 Ascend 910C serving topology."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from probe_a3_wo_b_collectives import LOCAL_K, TP, WEIGHT, WORLD, load_weight


ROW_COUNTS = (4, 5, 8, 10, 12, 15, 16, 20, 128)
DRAFT_WEIGHTS = tuple(f"mtp.{layer}.attn.wo_b.weight" for layer in range(3))


def result_digest(value):
    return sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(actual, expected):
    error = (actual.float() - expected.float()).abs()
    assert torch.isfinite(error).all()
    return {"different_values": int((actual != expected).sum()), "max_abs_error": float(error.max())}


def groups(rank):
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": 2, "hccl_buffer_size": 64}
    for start in range(0, WORLD, TP):
        ranks = list(range(start, start + TP))
        aiv = dist.new_group(ranks, backend="hccl")
        aicpu = dist.new_group(ranks, backend="hccl", pg_options=options)
        if rank in ranks:
            selected = aiv, aicpu
    return selected


def sample(weight, device, rank, rows, aiv, aicpu):
    tensors = [
        torch.randn(rows, LOCAL_K, generator=torch.Generator().manual_seed(10080 + rank * 4 + case))
        .to(dtype=torch.bfloat16, device=device)
        for case in range(2)
    ]
    reference = []
    for value in tensors:
        partial = F.linear(value, weight)
        gathered = [torch.empty_like(partial) for _ in range(TP)]
        dist.all_gather(gathered, partial, group=aiv)
        reference.append(torch.stack([t.cpu().double() for t in gathered]).sum(0).bfloat16())

    def project(value, dtype, group):
        output = F.linear(value, weight).to(dtype)
        dist.all_reduce(output, group=group)
        return output.to(torch.bfloat16)

    observed = {}
    for name, dtype, group in (("aiv_bf16", torch.bfloat16, aiv),
                               ("aiv_fp32", torch.float32, aiv),
                               ("aicpu_bf16", torch.bfloat16, aicpu)):
        active = tensors[0].clone()
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            eager = [project(value, dtype, group).cpu() for value in tensors]
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            graph_output = project(active, dtype, group)
        records = []
        for case, (value, expected) in enumerate(zip(tensors, reference, strict=True)):
            active.copy_(value)
            graph.replay()
            captured = graph_output.cpu()
            eager_changes = graph_changes = 0
            for repeat in range(8):
                # Vary which sender reaches the collective last.
                sleep(((rank + repeat) % TP) * 0.0002)
                eager_changes += int(not torch.equal(project(value, dtype, group).cpu(), eager[case]))
                graph.replay()
                graph_changes += int(not torch.equal(captured, graph_output.cpu()))
            timings = []
            for _ in range(3):
                dist.barrier(group=aiv)
                torch.npu.synchronize()
                start = perf_counter()
                for _ in range(40):
                    graph.replay()
                torch.npu.synchronize()
                timings.append((perf_counter() - start) * 1000 / 40)
            records.append({
                "input": case, "eager_vs_fp64_sum": compare(eager[case], expected),
                "graph_vs_fp64_sum": compare(captured, expected),
                "graph_vs_eager": compare(captured, eager[case]),
                "eager_repeat_changes": eager_changes, "graph_repeat_changes": graph_changes,
                "comparison_repeats": 8, "graph_ms": median(timings),
                "graph_sha256": result_digest(captured),
            })
        assert records[0]["graph_sha256"] != records[1]["graph_sha256"]
        observed[name] = records
    return observed


@torch.inference_mode()
def run(model, output, row_counts, weight_name):
    rank = int(os.environ["RANK"])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=100))
    assert dist.get_world_size() == WORLD and not os.environ.get("HCCL_DETERMINISTIC")
    aiv, aicpu = groups(rank)
    weight, digest = load_weight(model, rank % TP, device, weight_name)
    receipt = {"rank": rank, "weight": weight_name, "weight_sha256": digest, "rows": {}}
    for rows in row_counts:
        receipt["rows"][rows] = sample(weight, device, rank, rows, aiv, aicpu)
    (output / f"rank-{rank:02}.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, choices=ROW_COUNTS, nargs="+", default=(20, 128))
    parser.add_argument("--weight", choices=(WEIGHT, *DRAFT_WEIGHTS), default=WEIGHT)
    arguments = parser.parse_args()
    if len(set(arguments.rows)) != len(arguments.rows):
        parser.error("--rows must be unique")
    run(arguments.model, arguments.output, arguments.rows, arguments.weight)
