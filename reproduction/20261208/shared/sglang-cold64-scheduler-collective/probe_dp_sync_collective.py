"""Compare exact CPU exchanges for the 13-column SGLang DP scheduler row."""

import argparse
import ast
import errno
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


SOURCE_SHA = "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54"
WIDTH = 13
ORDER = ("gather_broadcast", "ring_list", "slot_sum", "ring_tensor",
         "ring_tensor", "slot_sum", "ring_list", "gather_broadcast")
SHARED_ORDER = ("gather_broadcast", "shared", "shared", "gather_broadcast")


def baseline(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Scheduler adapter differs from the selected image")
    method, = (node for node in ast.parse(data).body
               if isinstance(node, ast.FunctionDef) and node.name == "exchange_sync_rows")
    namespace = {"torch": torch, "all_gather_single": dist.all_gather_into_tensor}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["exchange_sync_rows"]


def worker(rank, world_size, source, directory, cpus, loops, library, order):
    os.sched_setaffinity(0, {cpus[rank]})
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=80))
    try:
        original = baseline(source)
        group = dist.group.WORLD
        local = torch.tensor([8192, 1, 1, 1, 0, -1, 1, 32768, 0, rank & 1,
                              17592186044416 + rank, 0, 8], dtype=torch.int64)
        global_flat = torch.empty(world_size * WIDTH, dtype=torch.int64)
        views = list(global_flat.view(world_size, WIDTH).unbind())

        def gather_broadcast():
            original(global_flat, local, group)

        def ring_list():
            dist.all_gather(views, local, group=group)

        def ring_tensor():
            dist.all_gather_into_tensor(global_flat, local, group=group)

        def slot_sum():
            global_flat.zero_()
            views[rank].copy_(local)
            dist.all_reduce(global_flat, group=group)

        exchanges = dict(gather_broadcast=gather_broadcast, ring_list=ring_list,
                         ring_tensor=ring_tensor, slot_sum=slot_sum)
        if library:
            from dp_sync_shm import SharedExchange

            shared = SharedExchange(library, directory / "exchange.bin", world_size, WIDTH)
            input_address, output_address = local.data_ptr(), global_flat.data_ptr()

            def exchange_shared():
                shared.exchange(rank, input_address, output_address, 30000)

            exchanges["shared"] = exchange_shared
        samples = []
        expected = local.repeat(world_size, 1)
        expected[:, 9] = torch.arange(world_size) % 2
        expected[:, 10] = 17592186044416 + torch.arange(world_size)
        for arm, name in enumerate(order):
            operation = exchanges[name]
            dist.barrier()
            for run in range(12):
                local[0] = 8192 + run
                operation()
            expected[:, 0] = 8203
            assert torch.equal(global_flat.view_as(expected), expected)
            dist.barrier()
            latency = []
            for epoch in range(loops):
                local[0] = epoch
                start = perf_counter_ns()
                operation()
                latency.append(perf_counter_ns() - start)
            expected[:, 0] = loops - 1
            assert torch.equal(global_flat.view_as(expected), expected)
            samples.append({"arm": arm, "method": name, "latency_ns": latency})
        (directory / f"rank-{rank}.json").write_text(json.dumps(samples))
        if library:
            shared.close()
    finally:
        dist.destroy_process_group()


def summarize(directory, world_size, order):
    rank_samples = [json.loads((directory / f"rank-{rank}.json").read_bytes()) for rank in range(world_size)]
    arms = []
    for arm, name in enumerate(order):
        measurements = [records[arm] for records in rank_samples]
        assert all(row["method"] == name for row in measurements)
        maxima = sorted(max(calls) / 1000 for calls in zip(*(r["latency_ns"] for r in measurements), strict=True))
        arms.append({"arm": arm, "method": name, "collectives": len(maxima),
                     "max_rank_p50_us": median(maxima), "max_rank_p99_us": maxima[int(.99 * (len(maxima) - 1))],
                     "max_rank_mean_us": sum(maxima) / len(maxima)})
    return {"scope": "Single-host CPU Gloo, exact 13-column int64 exchange, one pinned CPU per rank",
            "source_sha256": SOURCE_SHA, "world_size": world_size, "arms": arms}


def verify_timeout(library, directory):
    from dp_sync_shm import SharedExchange

    exchange = SharedExchange(library, directory / "timeout.bin", 2, WIDTH, create=True)
    local = torch.zeros(WIDTH, dtype=torch.int64)
    result = torch.empty(2 * WIDTH, dtype=torch.int64)
    try:
        for rank, expected_error in enumerate((errno.ETIMEDOUT, errno.ECANCELED)):
            try:
                exchange.exchange(rank, local.data_ptr(), result.data_ptr(), 50)
            except OSError as err:
                if err.errno != expected_error:
                    raise
            else:
                raise AssertionError("Missing peer must fail and wake the exchange")
    finally:
        exchange.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--loops", type=int, default=700)
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--cpus", type=int, nargs="+")
    parser.add_argument("--shm-library", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve(strict=True)
    available = os.sched_getaffinity(0)
    cpus = args.cpus or sorted(available)[:args.world_size]
    assert len(set(cpus)) == len(cpus) == args.world_size and set(cpus) <= available
    torch.set_num_threads(1)
    order = SHARED_ORDER if args.shm_library else ORDER
    if args.shm_library:
        from dp_sync_shm import SharedExchange

        shared = SharedExchange(args.shm_library, directory / "exchange.bin", args.world_size, WIDTH, create=True)
        shared.close()
        verify_timeout(args.shm_library, directory)
    mp.start_processes(worker, args=(args.world_size, args.source, directory, cpus, args.loops, args.shm_library, order),
                       nprocs=args.world_size, start_method="fork", join=True)
    report = summarize(directory, args.world_size, order)
    if args.shm_library:
        report["shared_timeout_and_poison_verified"] = True
    report["cpus"] = cpus
    (directory / "collective.json").write_text(json.dumps(report, indent=2) + "\n")
