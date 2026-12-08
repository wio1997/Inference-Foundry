"""Exercise sixteen Gloo ranks with four attention DP groups of four replicas."""

from pathlib import Path
from types import SimpleNamespace
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3_tail_dp_exchange import collapse_a3_tail_rows, gather_a3_tail_rows


EXPECTED = [128, 7, 0, 19]


def all_gather_single(output, payload, *, group):
    dist.all_gather(list(output.chunk(dist.get_world_size(group))), payload, group=group)


def rank_test(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=16, init_method=rendezvous)
    try:
        dp_rank = (rank * 3) % 4
        parallel = SimpleNamespace(attn_dp_rank=dp_rank, attn_dp_size=4, attn_tp_size=4,
                                   tp_group=SimpleNamespace(world_size=16, cpu_group=dist.group.WORLD))
        assert gather_a3_tail_rows(EXPECTED[dp_rank], 4, parallel, all_gather_single) == EXPECTED
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    pairs = [(rank, rows) for rank, rows in enumerate(EXPECTED) for _ in range(4)]
    for shifted in (pairs[:-1], pairs[:-1] + [(3, 20)]):
        try:
            collapse_a3_tail_rows(shifted, 4, 4)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete or inconsistent attention DP replicas passed")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        mp.start_processes(rank_test, args=((Path(directory) / "group").as_uri(),), nprocs=16, start_method="fork")
    print("All 16 Gloo ranks received four ordered counts, including idle rows; bad replica layouts rejected.")
