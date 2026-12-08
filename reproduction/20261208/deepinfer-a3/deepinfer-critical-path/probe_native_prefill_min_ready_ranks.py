"""Exercise both Prefill votes and the empty-result fallback on four CPU ranks."""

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


def request(seq_id):
    tokens = np.arange(8, dtype=np.int32) + 10
    sampling = SamplingParams(max_tokens=8, temperature=0, ignore_eos=True)
    sampling.eos_id = 2
    return Sequence(seq_id=seq_id, prompt_token_ids=tokens, compressed_prompt_token_ids=tokens,
                    multi_modal_data=None, block_size=16, request_id=f"fixture-{seq_id}",
                    user_id="fixture", sampling_params=sampling, arrival_time=0.0, golden_token_ids=[])


def create_scheduler(minimum, capacity=2):
    config = SchedulerConfig(32, capacity, 128, chunked_prefill=True,
                             prefill_attempt_interval=70, prefill_any_attempt_interval=8)
    config.prefill_min_ready_ranks = minimum
    config.engine_type = int(EngineType.NORMAL.value)
    return Scheduler(16, BlockManager(128), None, 2, dist.group.WORLD, config,
                     0, 0, 256, None, [], 4, 200, False)


def schedule(scheduler, pool):
    metadata, outputs = scheduler.schedule(pool)
    count = len(outputs.scheduled_seqs)
    result = [bool(outputs.prompt_run), count]
    scheduler.process_outputs(outputs, torch.empty(0, dtype=torch.int32),
                              torch.full((count,), 3, dtype=torch.int32), None)
    pool.release(metadata)
    return result


def run_case(rank, minimum, ready_ranks, decode_step, expected_prefill):
    scheduler = create_scheduler(minimum)
    scheduler.decode_step = decode_step
    if rank in ready_ranks:
        scheduler.add_sequence(request(rank + 1))
    step = schedule(scheduler, SequenceMetadataPool())
    assert step == [expected_prefill, int(expected_prefill and rank in ready_ranks)], (rank, step)
    dist.barrier()
    return step


def full_slots_return_decode(rank):
    scheduler = create_scheduler(3, capacity=1)
    pool = SequenceMetadataPool()
    scheduler.add_sequence(request(rank + 1))
    first = schedule(scheduler, pool)
    assert first == [True, 1]
    if rank != 3:
        scheduler.add_sequence(request(rank + 17))
    step = schedule(scheduler, pool)
    assert step == [False, 1], (rank, step)
    dist.barrier()
    return step


def worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        results = {
            "legacy_three_not_admitted": run_case(rank, 0, (0, 1, 2), 0, False),
            "legacy_all_admitted": run_case(rank, 0, (0, 1, 2, 3), 0, True),
            "explicit_four_preserves_all": run_case(rank, 4, (0, 1, 2), 0, False),
            "three_ready": run_case(rank, 3, (0, 1, 3), 0, True),
            "two_ready": run_case(rank, 3, (0, 3), 0, False),
            "none_ready": run_case(rank, 3, (), 0, False),
            "any8_still_allows_one": run_case(rank, 3, (3,), 8, True),
            "any_precedes_regular_vote": run_case(rank, 3, (3,), 280, True),
            "full_slots_return_decode": full_slots_return_decode(rank),
        }
        try:
            create_scheduler(5)
        except RuntimeError as error:
            assert "prefill_min_ready_ranks" in str(error)
        else:
            raise AssertionError("Accepted a threshold above DP size")
        results["invalid_threshold_rejected"] = True
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        if rank == 0:
            document = {"ranks": 4, "scope": "Native scheduler with Gloo CPU ranks, no model or NPU",
                        "step_format": ["prefill", "scheduled_requests"], "per_rank": gathered}
            Path(output).write_text(json.dumps(document, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    output = Path("/candidate/native-prefill-min-ready-ranks-probe.json")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        rendezvous = (Path(directory) / "gloo-store").as_uri()
        mp.start_processes(worker, args=(rendezvous, str(output)), nprocs=4, start_method="fork")
