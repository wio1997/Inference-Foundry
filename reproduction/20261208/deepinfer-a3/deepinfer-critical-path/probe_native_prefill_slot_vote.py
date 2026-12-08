"""Check regular Prefill votes with one full DP group on the native scheduler."""

from datetime import timedelta
import json
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepinfer._C.engine import BlockManager, Scheduler, SequenceMetadataPool
from deepinfer.config import SchedulerConfig
from deepinfer.engine.engine_type import EngineType
from probe_native_prefill_min_ready_ranks import request, schedule


def probe_case(rank, *, require_slot, full_rank, step, expected):
    config = SchedulerConfig(32, 2, 128, chunked_prefill=True,
                             prefill_attempt_interval=70, prefill_any_attempt_interval=8)
    config.engine_type = int(EngineType.NORMAL.value)
    config.prefill_min_ready_ranks = 0
    config.prefill_vote_requires_free_slot = require_slot
    scheduler = Scheduler(16, BlockManager(128), None, 2, dist.group.WORLD, config,
                          0, 0, 256, None, [], 4, 200, False)
    pool = SequenceMetadataPool()
    initially_full = rank == full_rank
    scheduler.add_sequence(request(rank + 1))
    if initially_full:
        scheduler.add_sequence(request(rank + 17))
    assert schedule(scheduler, pool) == [True, 2 if initially_full else 1]
    scheduler.add_sequence(request(rank + 33))
    scheduler.decode_step = step
    result = schedule(scheduler, pool)
    assert result == expected[rank], (rank, step, result, expected)
    dist.barrier()
    return result


def worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        partial_prefill = [[True, 0], [True, 1], [True, 1], [True, 1]]
        all_decode = [[False, 2], [False, 1], [False, 1], [False, 1]]
        results = {
            "legacy_full_rank_votes_yes": probe_case(rank, require_slot=False, full_rank=0, step=0,
                                                     expected=partial_prefill),
            "regular_zero_defers_when_one_rank_is_full": probe_case(rank, require_slot=True, full_rank=0, step=0,
                                                                   expected=all_decode),
            "regular_positive_defers_when_one_rank_is_full": probe_case(rank, require_slot=True, full_rank=0, step=70,
                                                                       expected=all_decode),
            "regular_all_have_room": probe_case(rank, require_slot=True, full_rank=None, step=0,
                                                expected=[[True, 1]] * 4),
            "any_eight_still_admits_peers": probe_case(rank, require_slot=True, full_rank=0, step=8,
                                                      expected=partial_prefill),
            "overlap_still_uses_any": probe_case(rank, require_slot=True, full_rank=0, step=280,
                                                 expected=partial_prefill),
        }
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        if rank == 0:
            report = {"scope": "四个 ARM64 CPU Gloo rank 调用原生 DeepInfer 调度器",
                      "step_format": ["prefill", "scheduled_requests"], "per_rank": gathered}
            Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    output = Path("/candidate/native-prefill-slot-vote-probe.json")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        rendezvous = (Path(directory) / "gloo-store").as_uri()
        mp.start_processes(worker, args=(rendezvous, str(output)), nprocs=4, start_method="fork")
