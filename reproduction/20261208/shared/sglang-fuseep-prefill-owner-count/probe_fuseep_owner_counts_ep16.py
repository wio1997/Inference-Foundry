"""Check exact capacity and host-visible latency on the same EP16 communicator."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu


def load(path):
    spec = spec_from_file_location("selected_fuseep", path)
    if not spec or not spec.loader:
        raise ValueError("Missing prepared FuseEP source")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # The same communicator is used by the legacy and direct entry points.
    module._USE_OWNER_COUNTS = False
    return module


def inputs(rank, rows, distribution):
    gen = torch.Generator().manual_seed(3179 + rank * 11)
    ids = torch.randint(0, 400, (rows, 6), dtype=torch.int32, generator=gen)
    active = torch.rand(rows, generator=gen) > 0.125
    if distribution == "skew":
        ids[:, :4] %= 25
    ids.masked_fill_(~active[:, None], 0)
    return ids.npu(), active.npu()


def timed(ops, group):
    timings = [[], []]
    for side in (0, 1, 1, 0):
        # Synchronize the trial boundary, not each operation under measurement.
        dist.barrier(group=group)
        for _ in range(4):
            ops[side]()
        for _ in range(20):
            begin = perf_counter_ns()
            ops[side]()
            timings[side].append((perf_counter_ns() - begin) / 1_000_000)
    return [median(arm) for arm in timings]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group(backend="hccl")
    if dist.get_world_size() != 16:
        raise ValueError("Expected the 16 logical devices of a single A3 host")
    group = dist.group.WORLD
    module = load(args.candidate)
    ceiling = 196608
    results = []
    with torch.inference_mode():
        for case in ("uniform", "skew", "empty_source_rank"):
            ids, active = inputs(rank, 0 if case == "empty_source_rank" and rank == 0 else 2048, case)

            def legacy():
                return module.exact_received_capacity(ids, active, group, 400, ceiling)

            def direct():
                return module._exact_owner_capacity(ids, active, group, ceiling, dist)

            at, bt = legacy(), direct()
            if at != bt:
                raise ValueError(f"Different accepted capacity in {case}: {at}, {bt}")
            results.append({
                "distribution": case,
                "local_rows": ids.shape[0],
                "identical_capacity": at,
                "capacity_probe_median_ms": dict(zip(("legacy", "direct"), timed((legacy, direct), group))),
            })
        ids, active = inputs(rank, 2048, "uniform")
        if rank == 0:
            ids[0, 0] = 400
            active[0] = True
        try:
            module._exact_owner_capacity(ids, active, group, ceiling, dist)
        except ValueError as error:
            if "1 invalid active expert routes" not in str(error):
                raise
        else:
            raise ValueError("The invalid route was not rejected on all ranks")
    with (args.output_dir / f"rank-{rank:02d}.json").open("x") as stream:
        json.dump({"rank": rank, "invalid_route_rejected": True, "cases": results}, stream, indent=2)
        stream.write("\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
