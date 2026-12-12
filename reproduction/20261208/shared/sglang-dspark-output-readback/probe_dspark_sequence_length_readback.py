"""Check the native FutureMap copy branches on one Ascend device."""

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


SOURCE_SHA = "e0e7ebf3bf688b456d824678156379cc874505ce89dd6dfdf8bd0916948d45c0"
POOL_ROWS = 17
BACKLOG_CALLS = 32
REPEATS = 12


def exercise(mode, private_copy, expected, host_indices, device_indices, buffers, streams, work,
             later=None, latest_event=False):
    producer, schedule, copy = streams
    seq_lens, device_values, pinned = buffers
    left, right, out = work
    published, schedule_tail = torch.npu.Event(), torch.npu.Event()

    def backlog():
        for _ in range(BACKLOG_CALLS):
            torch.mm(left, right, out=out)

    with torch.npu.stream(producer):
        if mode == "producer_backlog":
            backlog()
        seq_lens.copy_(device_values)
        published.record()
    if later is not None:
        published.synchronize()
    future = SimpleNamespace(publish_ready=published, new_seq_lens_buf=seq_lens, needs_cpu_seq_lens=True,
                             fwd_prepare_d2h_stream=copy if private_copy else None,
                             new_seq_lens_cpu_pinned=pinned if private_copy else None,
                             device=torch.device("npu", 0), _publish_fresh=True)
    batch = SimpleNamespace(spec_info=SimpleNamespace(future_indices=device_indices),
                            req_pool_indices_cpu=host_indices)

    with torch.npu.stream(schedule):
        if mode in ("schedule_backlog", "schedule_stash"):
            backlog()
        if later is not None:
            seq_lens.copy_(later[1])
            if latest_event:
                future.publish_ready = torch.npu.Event()
                future.publish_ready.record()
            backlog()
        schedule_tail.record()
        start = perf_counter_ns()
        FutureMap.resolve_seq_lens_cpu(future, batch)
        end = perf_counter_ns()
        producer_was_ready = future.publish_ready.query()
        schedule_tail_pending = not schedule_tail.query()
    assert producer_was_ready, "Host returned before the lengths were published"
    expected_host = expected if later is None else later[0]
    host_matches_latest = bool(torch.equal(batch.seq_lens_cpu, expected_host))
    if later is None or not private_copy or latest_event:
        assert host_matches_latest
    elif not host_matches_latest:
        assert bool(((batch.seq_lens_cpu == expected) | (batch.seq_lens_cpu == later[0])).all())
        expected_host = batch.seq_lens_cpu
    assert batch.seq_lens_sum == int(expected_host.sum())
    torch.npu.synchronize()
    assert torch.equal(batch.seq_lens.cpu(), expected if later is None else later[0])
    return {"host_ms": (end - start) / 1e6, "schedule_tail_pending_at_return": schedule_tail_pending,
            "host_matches_latest": host_matches_latest}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    source = Path(inspect.getfile(FutureMap))
    assert sha256(source.read_bytes()).hexdigest() == SOURCE_SHA
    streams = tuple(torch.npu.Stream() for _ in range(3))
    seq_lens = torch.zeros(POOL_ROWS, dtype=torch.int64, device="npu")
    pinned = torch.empty(POOL_ROWS, dtype=torch.int64, pin_memory=True)
    assert pinned.is_pinned()
    matrix = torch.full((2048, 2048), 0.25, device="npu", dtype=torch.bfloat16)
    work = matrix, torch.full_like(matrix, 0.5), torch.empty_like(matrix)
    fixtures = []
    for index in range(REPEATS + 2):
        size = (1, 2, 4)[index % 3]
        slots = torch.tensor((11, 2, 15, 5)[:size], dtype=torch.int64)
        host_values = 131072 + 13 * torch.arange(POOL_ROWS, dtype=torch.int64) + 7 * index
        fixtures.append((host_values[slots], slots, slots.to("npu"), (seq_lens, host_values.to("npu"), pinned)))
    torch.npu.synchronize()
    cases = {}
    for mode in ("idle", "schedule_backlog", "producer_backlog"):
        pairs = []
        for index, fixture in enumerate(fixtures):
            result = {}
            for private in ((False, True) if index % 2 == 0 else (True, False)):
                result["private_copy" if private else "native_cpu_pull"] = exercise(mode, private, *fixture, streams, work)
            if index >= 2:
                pairs.append({"active_slots": len(fixture[1]), **result})
        cases[mode] = {
            "validated_pairs": len(pairs),
            "arms": {name: {"median_host_ms": median(p[name]["host_ms"] for p in pairs),
                            "schedule_pending_count": sum(p[name]["schedule_tail_pending_at_return"] for p in pairs)}
                     for name in ("native_cpu_pull", "private_copy")},
            "median_paired_private_minus_native_ms": median(p["private_copy"]["host_ms"] - p["native_cpu_pull"]["host_ms"] for p in pairs),
            "pairs": pairs,
        }
    stash = []
    for fixture in fixtures[2:]:
        expected, _, _, (_, original, _) = fixture
        later = expected + 37, original + 37
        torch.npu.synchronize()
        stash.append({
            name: exercise("schedule_stash", private, *fixture, streams, work, later=later, latest_event=latest)
            for name, private, latest in (("native_cpu_pull", False, False), ("private_copy", True, False),
                                          ("private_copy_latest_write", True, True))
        })
    print(json.dumps({
        "scope": "FutureMap method from the pinned image with synthetic published lengths and matrix-multiply backlog. Producer readiness, CPU lengths, their sum and final NPU lengths verified separately.",
        "native_future_map_sha256": SOURCE_SHA, "torch": version("torch"), "torch_npu": version("torch-npu"),
        "synthetic_length_pool_rows": POOL_ROWS, "active_slots": [1, 2, 4], "backlog_matrix_multiplications": BACKLOG_CALLS,
        "cases": cases, "schedule_stash_litmus": {
            "scope": "A schedule-stream write follows an older completed publication and precedes more unrelated work. Two private-stream arms wait for the old and latest writes respectively.",
            "pairs": stash,
            "arms_with_host_not_matching_latest": {name: sum(not row[name]["host_matches_latest"] for row in stash)
                                                   for name in ("native_cpu_pull", "private_copy", "private_copy_latest_write")},
        },
    }, indent=2))


if __name__ == "__main__":
    main()
