"""Exercise the staged FutureMap and slot helper together on one NPU."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import torch
import torch_npu


OVERLAP_SHA = "3a6eea2feba18d9c0cef5c9e133ffb178111fa9f81e92ef2a2ea6e406a929cfb"
HELPER_SHA = "7569edfd180c2a63b9eb332760681f3b34664461614a34b2a348a93ed8410de8"


def candidate():
    source = Path("task18_slot_length_overlap_utils.py").resolve()
    assert sha256(source.read_bytes()).hexdigest() == OVERLAP_SHA
    assert sha256(Path("c256_slot_length_readback.py").read_bytes()).hexdigest() == HELPER_SHA
    name = "task18_integrated_future_map"
    spec = spec_from_file_location(name, source)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Relay bypass is EAGLE-only. This fixture supplies no server context.
    module.spec_relay_bypass_enabled = lambda _: False
    return module.FutureMap


def batch(slots, generation=0):
    host = torch.tensor(slots, dtype=torch.int64)
    indices = host.to("npu")
    requests = [SimpleNamespace(rid=f"req-{i}-{generation}", kv=SimpleNamespace(req_pool_idx=i))
                for i in slots]
    return SimpleNamespace(req_pool_indices=indices, req_pool_indices_cpu=host, reqs=requests,
                           spec_info=SimpleNamespace(future_indices=indices))


def publish(mapping, b, values):
    keys = mapping.task18_slot_readback.begin_forward(b, b.req_pool_indices)
    assert keys
    mapping.publish(b.req_pool_indices, values, task18_slot_keys=keys)


def exercise(Native, count, round_number, producer, schedule, work):
    spec = SimpleNamespace(is_dspark=lambda: True, is_some=lambda: True)
    backing = SimpleNamespace(req_to_token=torch.empty((17, 16), device="npu", dtype=torch.int64))
    mapping = Native("npu:0", spec, backing)
    assert mapping.task18_slot_readback is not None
    assert mapping.fwd_prepare_d2h_stream is None
    active = batch((11, 2, 15, 5)[:count])
    unrelated = batch((16,))
    old = 131072 + torch.arange(count, dtype=torch.int64) + round_number * 7
    new = old + 37
    old_dev, new_dev = old.to("npu"), new.to("npu")
    late_values = torch.tensor([131173], dtype=torch.int64, device="npu")
    torch.npu.synchronize()
    left, right, out = work

    with torch.npu.stream(producer):
        publish(mapping, active, old_dev)
        for _ in range(32):
            torch.mm(left, right, out=out)
        publish(mapping, unrelated, late_values)
    with torch.npu.stream(schedule):
        started = perf_counter_ns()
        mapping.resolve_seq_lens_cpu(active)
        host_ms = (perf_counter_ns() - started) / 1e6
        pending = not mapping.publish_ready.query()
    assert torch.equal(active.seq_lens_cpu, old) and active.seq_lens_sum == int(old.sum())
    assert mapping.task18_slot_readback.counts.get("slot_copy_global_pending" if pending else "slot_copy_global_ready", 0) == 1
    first_snapshot = active.seq_lens_cpu
    torch.npu.synchronize()
    assert torch.equal(active.seq_lens.cpu(), old)

    with torch.npu.stream(producer):
        publish(mapping, active, new_dev)
    with torch.npu.stream(schedule):
        mapping.resolve_seq_lens_cpu(active)
    assert torch.equal(active.seq_lens_cpu, new) and torch.equal(first_snapshot, old)
    torch.npu.synchronize()
    assert torch.equal(active.seq_lens.cpu(), new)

    reused = batch(tuple(active.req_pool_indices_cpu.tolist()), generation=1)
    torch.npu.synchronize()
    with torch.npu.stream(schedule):
        # The mechanism has no publication for this request identity.
        mapping.resolve_seq_lens_cpu(reused)
    assert mapping.task18_slot_readback.counts.get("untracked_writer") == 1
    assert torch.equal(reused.seq_lens_cpu, new)
    with torch.npu.stream(producer):
        # Unknown writer keys must invalidate tracked state.
        mapping.publish(active.req_pool_indices, old_dev)
    with torch.npu.stream(schedule):
        mapping.resolve_seq_lens_cpu(active)
    assert mapping.task18_slot_readback.counts.get("untracked_writer") == 2
    assert torch.equal(active.seq_lens_cpu, old)
    torch.npu.synchronize()
    return {"active_slots": count, "host_ms": host_ms, "returned_before_unrelated_publication": pending,
            "older_batch_cpu_lengths_retained": True, "unknown_or_reused_slots_fell_back": True}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    os.environ["SGLANG_TASK18_NPU_SLOT_SEQ_LEN_COPY"] = "1"
    impl = candidate()
    producer, schedule = torch.npu.Stream(), torch.npu.Stream()
    left = torch.full((2048, 2048), 0.25, device="npu", dtype=torch.bfloat16)
    work = left, torch.full_like(left, 0.5), torch.empty_like(left)
    torch.npu.synchronize()
    rows = [exercise(impl, (1, 2, 4)[i % 3], i, producer, schedule, work) for i in range(12)]
    print(json.dumps({
        "scope": "Candidate overlay and helper together on one NPU with synthetic request metadata and work; no model serving.",
        "future_map_sha256": OVERLAP_SHA, "slot_helper_sha256": HELPER_SHA,
        "all_checks_passed": True, "runs": rows,
        "returned_before_unrelated_publication": sum(row["returned_before_unrelated_publication"] for row in rows),
        "median_host_ms": median(row["host_ms"] for row in rows),
    }, indent=2))


if __name__ == "__main__":
    main()
