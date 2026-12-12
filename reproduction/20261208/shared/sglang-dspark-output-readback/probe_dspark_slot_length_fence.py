"""Test reading only active sequence-length rows behind their last writers."""

from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
import torch_npu

from sglang.srt.managers.overlap_utils import FutureMap


SOURCE = "e0e7ebf3bf688b456d824678156379cc874505ce89dd6dfdf8bd0916948d45c0"
WORK_CALLS = 32
ROWS = 17
REPEATS = 12


def exercise(layout, mode, case, streams, buffers, work):
    slots, host_slots, device_slots, device_values, replacement, host_values = case
    producer, schedule, copy = streams
    lengths, pinned = buffers
    left, right, out = work
    first_write, last_write = torch.npu.Event(), torch.npu.Event()
    changed = 16 if layout == "unrelated_row" else slots[0]
    with torch.npu.stream(producer):
        lengths.copy_(device_values)
        first_write.record()
        for _ in range(WORK_CALLS):
            torch.mm(left, right, out=out)
        lengths[changed:changed + 1].copy_(replacement)
        last_write.record()

    batch = SimpleNamespace(spec_info=SimpleNamespace(future_indices=device_slots), req_pool_indices_cpu=host_slots)
    future = SimpleNamespace(publish_ready=last_write, new_seq_lens_buf=lengths, needs_cpu_seq_lens=True,
                             fwd_prepare_d2h_stream=None, new_seq_lens_cpu_pinned=None, _publish_fresh=True)
    with torch.npu.stream(schedule):
        start = perf_counter_ns()
        if mode == "native":
            FutureMap.resolve_seq_lens_cpu(future, batch)
        else:
            # Preserve the original dependency for the device-side view.
            last_write.wait()
            batch.seq_lens = lengths[device_slots]
            fences = [first_write] if changed not in slots else [first_write, last_write]
            for fence in fences:
                copy.wait_event(fence)
            with torch.npu.stream(copy):
                for i, slot in enumerate(slots):
                    pinned[i:i + 1].copy_(lengths[slot:slot + 1], non_blocking=True)
            copy.synchronize()
            batch.seq_lens_cpu = pinned[:len(slots)]
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        end = perf_counter_ns()
        returned_before_latest = not last_write.query()
    expected = host_values[host_slots].clone()
    if changed in slots:
        expected[slots.index(changed)] += 37
    assert torch.equal(batch.seq_lens_cpu, expected)
    assert batch.seq_lens_sum == int(expected.sum())
    torch.npu.synchronize()
    assert torch.equal(batch.seq_lens.cpu(), expected)
    return {"host_ms": (end - start) / 1e6, "returned_before_latest_publication": returned_before_latest}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert sha256(Path(inspect.getfile(FutureMap)).read_bytes()).hexdigest() == SOURCE
    streams = tuple(torch.npu.Stream() for _ in range(3))
    lengths = torch.zeros(ROWS, dtype=torch.int64, device="npu")
    pinned = torch.empty(4, dtype=torch.int64, pin_memory=True)
    assert pinned.is_pinned()
    matrix = torch.full((2048, 2048), 0.25, device="npu", dtype=torch.bfloat16)
    work = matrix, torch.full_like(matrix, 0.5), torch.empty_like(matrix)
    results = {}
    for layout in ("unrelated_row", "active_row"):
        rounds = []
        for i in range(REPEATS + 2):
            slots = (11, 2, 15, 5)[:(1, 2, 4)[i % 3]]
            host_slots = torch.tensor(slots, dtype=torch.int64)
            host_values = 131072 + 13 * torch.arange(ROWS, dtype=torch.int64) + 7 * i
            changed = 16 if layout == "unrelated_row" else slots[0]
            replacement = (host_values[changed:changed + 1] + 37).to("npu")
            case = slots, host_slots, host_slots.to("npu"), host_values.to("npu"), replacement, host_values
            torch.npu.synchronize()
            order = ("native", "slot_fences") if i % 2 == 0 else ("slot_fences", "native")
            values = {mode: exercise(layout, mode, case, streams, (lengths, pinned), work) for mode in order}
            if i >= 2:
                rounds.append({"active_rows": len(slots), **values})
        results[layout] = {"verified_pairs": len(rounds),
                           "native_host_ms_median": median(row["native"]["host_ms"] for row in rounds),
                           "slot_fences_host_ms_median": median(row["slot_fences"]["host_ms"] for row in rounds),
                           "native_early": sum(row["native"]["returned_before_latest_publication"] for row in rounds),
                           "slot_fences_early": sum(row["slot_fences"]["returned_before_latest_publication"] for row in rounds),
                           "rounds": rounds}
    print(json.dumps({"scope": "Pinned single-device FutureMap resolver and explicit active-row copies. Work and slots are synthetic.",
                      "torch": version("torch"), "torch_npu": version("torch-npu"),
                      "future_map_native_sha256": SOURCE, "background_matmuls": WORK_CALLS, "results": results}, indent=2))


if __name__ == "__main__":
    main()
