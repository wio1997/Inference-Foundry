"""Exercise the actual packed scheduler mode and token budgets with four CPU ranks."""

from datetime import timedelta
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepinfer._C.engine import BlockManager, Scheduler, Sequence, SequenceMetadataPool
from deepinfer.config import SchedulerConfig
from deepinfer.engine.engine_type import EngineType
from deepinfer.sampling_params import SamplingParams


def request(seq_id, length):
    tokens = np.arange(length, dtype=np.int32) + 10
    sampling = SamplingParams(max_tokens=8, temperature=0, ignore_eos=True)
    sampling.eos_id = 2
    return Sequence(seq_id=seq_id, prompt_token_ids=tokens, compressed_prompt_token_ids=tokens,
                    multi_modal_data=None, block_size=16, request_id=f"test-{seq_id}",
                    user_id="fixture", sampling_params=sampling, arrival_time=0.0, golden_token_ids=[])


def schedule(scheduler, pool):
    metadata, outputs = scheduler.schedule(pool)
    count = len(outputs.scheduled_seqs)
    result = [bool(outputs.prompt_run), outputs.num_batched_tokens, count]
    scheduler.process_outputs(outputs, torch.empty(0, dtype=torch.int32),
                              torch.full((count,), 3, dtype=torch.int32), None)
    pool.release(metadata)
    return result


def run(rank, cap, initially_active):
    config = SchedulerConfig(32, 3, 128, chunked_prefill=True,
                             prefill_attempt_interval=70, prefill_any_attempt_interval=1)
    config.mixed_prefill_max_tokens = cap
    config.engine_type = int(EngineType.NORMAL.value)
    scheduler = Scheduler(16, BlockManager(128), None, 2, dist.group.WORLD, config,
                          0, 0, 256, None, [], 4, 200, False)
    pool = SequenceMetadataPool()
    if initially_active:
        scheduler.decode_step = 1
        if rank in initially_active:
            scheduler.add_sequence(request(rank + 1, 8))
        start = schedule(scheduler, pool)
        assert start == ([True, 8, 1] if rank in initially_active else [True, 0, 0]), (rank, start)
    scheduler.add_sequence(request(10 + rank, 64))
    prefill = schedule(scheduler, pool)
    assert prefill == [True, cap if cap and initially_active else 32, 1], (rank, cap, prefill)
    following = schedule(scheduler, pool)
    if cap and initially_active:
        assert following == ([False, 1, 1] if rank in initially_active else [False, 0, 0]), (rank, following)
        resumed = schedule(scheduler, pool)
        assert resumed == [True, cap, 1], (rank, resumed)
    else:
        assert following == [True, 32, 1], (rank, following)
        resumed = None
    dist.barrier()
    return {"first_long_prefill": prefill, "following_step": following, "resumed": resumed}


def worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        results = {
            "disabled_one_active_rank": run(rank, 0, (0,)),
            "enabled_no_active_rank": run(rank, 16, ()),
            "enabled_one_active_rank": run(rank, 16, (0,)),
            "enabled_all_active_ranks": run(rank, 16, (0, 1, 2, 3)),
            "full_budget_no_active_rank": run(rank, 32, ()),
            "full_budget_one_active_rank": run(rank, 32, (0,)),
            "full_budget_all_active_ranks": run(rank, 32, (0, 1, 2, 3)),
        }
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        if rank == 0:
            Path(output).write_text(json.dumps({"ranks": 4, "scope": "native scheduler, no model or NPU",
                                               "step_format": ["prefill", "tokens", "requests"],
                                               "per_rank": gathered}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    output = Path("/candidate/native-mixed-prefill-probe.json")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        path = Path(directory) / "gloo-store"
        mp.start_processes(worker, args=(path.as_uri(), str(output)), nprocs=4, start_method="fork")
