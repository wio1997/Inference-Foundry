"""Measure complete TP4 SparseFlashMla query exchange with two NPU waves."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu

from probe_sparse_prefill_layout import ENDPOINTS, HEAD_DIM, HEADS, LOCAL_ROWS, ROWS, TP_SIZE, make_data, prepare


WAVE_ROWS = LOCAL_ROWS // 2


class Exchange:
    def __init__(self, rows, device):
        shape = (TP_SIZE, rows, HEADS, HEAD_DIM)
        self.send = torch.empty(shape, dtype=torch.bfloat16, device=device)
        self.recv = torch.empty_like(self.send)
        self.wide = torch.empty((rows, TP_SIZE, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        self.outgoing = torch.empty_like(self.send)
        self.returned = torch.empty_like(self.send)

    def compute(self, ops, call):
        self.wide.copy_(self.recv.permute(1, 0, 2, 3))
        result, _ = ops.sparse(self.wide.flatten(1, 2), **call)
        return result

    def send_back(self, result):
        self.outgoing.copy_(result.reshape_as(self.wide).permute(1, 0, 2, 3))
        dist.all_to_all_single(self.returned.view(-1, HEADS, HEAD_DIM), self.outgoing.view(-1, HEADS, HEAD_DIM))


def baseline(ops, query, call, workspace):
    dist.all_to_all_single(workspace.recv.view_as(query), query)
    workspace.send_back(workspace.compute(ops, call))
    return workspace.returned.view_as(query)


def sequential(ops, query, calls, waves, output):
    windows = query.reshape(TP_SIZE, LOCAL_ROWS, HEADS, HEAD_DIM)
    for index, workspace in enumerate(waves):
        start = index * WAVE_ROWS
        workspace.send.copy_(windows[:, start:start + WAVE_ROWS])
        dist.all_to_all_single(workspace.recv.view(-1, HEADS, HEAD_DIM), workspace.send.view(-1, HEADS, HEAD_DIM))
        workspace.send_back(workspace.compute(ops, calls[index]))
        output[:, start:start + WAVE_ROWS].copy_(workspace.returned)
    return output.view_as(query)


def pipelined(ops, query, calls, waves, output, comm):
    compute = torch.npu.current_stream(query.device)
    windows = query.reshape(TP_SIZE, LOCAL_ROWS, HEADS, HEAD_DIM)
    received = [torch.npu.Event() for _ in waves]
    comm.wait_stream(compute)
    with torch.npu.stream(comm):
        for index, workspace in enumerate(waves):
            start = index * WAVE_ROWS
            workspace.send.copy_(windows[:, start:start + WAVE_ROWS])
            dist.all_to_all_single(workspace.recv.view(-1, HEADS, HEAD_DIM), workspace.send.view(-1, HEADS, HEAD_DIM))
            received[index].record(comm)
    for index, workspace in enumerate(waves):
        compute.wait_event(received[index])
        result = workspace.compute(ops, calls[index])
        produced = torch.npu.Event()
        produced.record(compute)
        with torch.npu.stream(comm):
            comm.wait_event(produced)
            result.record_stream(comm)
            workspace.send_back(result)
            start = index * WAVE_ROWS
            output[:, start:start + WAVE_ROWS].copy_(workspace.returned)
    compute.wait_stream(comm)
    return output.view_as(query)


def make_calls(ops, data, sink, rank, end, ratio):
    start = rank * LOCAL_ROWS

    def block(rows, first):
        local_end = end - ROWS + first + rows
        indices = data["cmp_sparse_indices"][first:first + rows].contiguous()
        print(f"planning rank {rank}, prefix {local_end}, rows {rows}, ratio {ratio}", flush=True)
        call = prepare(ops, {**data, "cmp_sparse_indices": indices}, sink, rows,
                       HEADS * TP_SIZE, local_end, ratio)[0]
        torch.npu.synchronize()
        return call

    return block(LOCAL_ROWS, start), tuple(block(WAVE_ROWS, start + offset) for offset in (0, WAVE_ROWS))


def parity(arm, query, expected):
    observed = arm(query)
    torch.npu.synchronize()
    equal = torch.equal(observed, expected)
    return {"bitwise_equal": equal,
            "max_abs_error": 0.0 if equal else (observed.float() - expected.float()).abs().max().item()}


def measure(arm, query):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    dist.barrier()
    torch.npu.synchronize()
    cpu_start = perf_counter_ns()
    start.record()
    arm(query)
    end.record()
    end.synchronize()
    return {"device_ms": start.elapsed_time(end), "synchronized_host_ms": (perf_counter_ns() - cpu_start) / 1e6}


def test(ops, rank, query, sink, end, ratio, trials, workspaces, comm):
    generator = torch.Generator().manual_seed(end + ratio)
    data = make_data(end, ratio, generator)
    whole, halves = make_calls(ops, data, sink, rank, end, ratio)
    large, waves, output = workspaces
    arms = {"current": lambda q: baseline(ops, q, whole, large),
            "serial_waves": lambda q: sequential(ops, q, halves, waves, output),
            "overlapped_waves": lambda q: pipelined(ops, q, halves, waves, output, comm)}
    # Check a fresh independent input after the first rendezvous, to catch a
    # wait placed on the wrong stream or a buffer reused before transfer ends.
    checks = {}
    for number, value in enumerate((query, -query)):
        expected = arms["current"](value).clone()
        torch.npu.synchronize()
        checks[str(number)] = {mode: parity(arm, value, expected) for mode, arm in arms.items() if mode != "current"}
    samples = {name: [] for name in arms}
    for turn in range(trials):
        order = list(arms) if turn % 2 == 0 else list(reversed(arms))
        for name in order:
            samples[name].append(measure(arms[name], query))
    return {"prefix_end": end, "ratio": ratio, "parity": checks, "samples": samples}


def run(extension, out, endpoints, ratios, trials):
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    device = torch.device("npu", rank)
    torch.npu.set_device(rank)
    torch.npu.init()
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(extension))
        ops = torch.ops.sglang_v41_a3_g4
        rng = torch.Generator().manual_seed(7108 + rank)
        query = torch.randn((ROWS, HEADS, HEAD_DIM), dtype=torch.bfloat16, generator=rng).to(device)
        sink = torch.linspace(-1.0, 1.0, steps=HEADS * TP_SIZE, device=device)
        buffers = (Exchange(LOCAL_ROWS, device), [Exchange(WAVE_ROWS, device) for _ in range(2)],
                   torch.empty((TP_SIZE, LOCAL_ROWS, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device))
        comm = torch.npu.Stream(device=device)
        report = {"rank": rank, "torch": torch.__version__, "torch_npu": torch_npu.__version__,
                  "extension_sha256": sha256(extension.read_bytes()).hexdigest(),
                  "query_rows": ROWS, "wave_rows_on_receiver": WAVE_ROWS, "cases": []}
        result = out / f"rank-{rank}.json"
        for end in endpoints:
            for ratio in ratios:
                case = test(ops, rank, query, sink, end, ratio, trials, buffers, comm)
                report["cases"].append(case)
                pending = result.with_suffix(".json.next")
                pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                pending.replace(result)
                dist.barrier()
                if rank == 0:
                    print(f"measured prefix {end}, ratio {ratio}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--endpoints", type=int, nargs="+", default=ENDPOINTS, choices=ENDPOINTS)
    parser.add_argument("--ratios", type=int, nargs="+", default=(1, 2), choices=(1, 2))
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    with torch.inference_mode():
        run(**vars(args))
