"""Exercise the real DeepInfer scheduler with four Gloo CPU ranks and no model."""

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


def create_request(rank):
    tokens = np.arange(8, dtype=np.int32) + 10
    params = SamplingParams(max_tokens=4, temperature=0, ignore_eos=True)
    params.eos_id = 2
    return Sequence(
        seq_id=rank + 1, prompt_token_ids=tokens, compressed_prompt_token_ids=tokens,
        multi_modal_data=None, block_size=16, request_id=f"fixture-{rank}",
        user_id="fixture", sampling_params=params, arrival_time=0.0, golden_token_ids=[],
    )


def run_case(rank, ready_ranks, patience, expected_modes):
    config = SchedulerConfig(32, 2, 128, chunked_prefill=True,
                             prefill_attempt_interval=70, prefill_any_attempt_interval=1,
                             prefill_coalesce_polls=patience)
    config.engine_type = int(EngineType.NORMAL.value)
    scheduler = Scheduler(16, BlockManager(128), None, 2, dist.group.WORLD, config,
                          0, 0, 128, None, [], 1, 100, False)
    pool = SequenceMetadataPool()
    scheduler.decode_step = 1
    if rank in ready_ranks:
        scheduler.add_sequence(create_request(rank))

    steps = []
    for expected in expected_modes:
        metadata, outputs = scheduler.schedule(pool)
        count = len(outputs.scheduled_seqs)
        assert outputs.prompt_run == expected
        assert count == (1 if expected and rank in ready_ranks else 0)
        steps.append([bool(outputs.prompt_run), count])
        pool.release(metadata)
    dist.barrier()
    return steps


def worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        result = {
            "original_any": run_case(rank, (0,), 0, (True,)),
            "bounded_single_group": run_case(rank, (0,), 4, (False, False, False, True)),
            "two_groups": run_case(rank, (0, 3), 4, (True,)),
            "no_ready_group": run_case(rank, (), 4, (False, False)),
        }
        gathered = [None] * 4
        dist.all_gather_object(gathered, result)
        if rank == 0:
            Path(output).write_text(json.dumps({"ranks": 4, "gloo_scheduler_results": gathered}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    output = Path("/candidate/native-scheduler-probe.json")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        path = Path(directory) / "gloo-store"
        mp.start_processes(worker, args=(path.as_uri(), str(output)), nprocs=4, start_method="fork")
