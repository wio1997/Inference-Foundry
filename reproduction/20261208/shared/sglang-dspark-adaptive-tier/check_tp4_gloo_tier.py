"""Exercise the pinned planner's CPU gather on sixteen local Gloo ranks."""

import argparse
import ast
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import multiprocessing


PLANNER_SHA = "cedbe99d97758e7520dc99c0ff0ae4b797ce6e1eb10455f4aeeea346ee675052"
DISTRIBUTED_UTILS_SHA = "c15020f4d013eff37daad37a9a96089d5bb70e7b7f192c6c22fb020148871f1b"
WORLD_SIZE = 16
CASES = (
    ((4, 8, 12, 8), 12),
    ((4, 8, 20, 8), 20),
    ((0, 5, 10, 15), 15),
    ((4, 8, -1, 12), None),
    ((0, 0, 0, 0), None),
)


def worker(rank, rendezvous, source):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(rendezvous).resolve().as_uri(),
                            rank=rank, world_size=WORLD_SIZE, timeout=timedelta(seconds=30))
    try:
        wanted = {"_maybe_gather_dp_verify_tier", "dp_global_verify_tier_num_tokens"}
        functions = [node for node in ast.walk(ast.parse(source))
                     if isinstance(node, ast.FunctionDef) and node.name in wanted]
        assert {fn.name for fn in functions} == wanted
        gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
        ns = SimpleNamespace
        scope = {"torch": torch, "get_parallel": lambda: ns(tp_group=ns(cpu_group=dist.group.WORLD)),
                 "all_gather_single": gather}
        exec("from __future__ import annotations\n" + "\n".join(ast.unparse(fn) for fn in functions), scope)
        exchange = scope["_maybe_gather_dp_verify_tier"]
        resolve = scope["dp_global_verify_tier_num_tokens"]

        enabled = ns(_dp_tier_gather_enabled=True)
        for tiers, expected in CASES:
            batch = ns(is_extend_in_batch=False)
            exchange(enabled, batch=batch, local_tier_num_tokens=tiers[rank // 4])
            vector = batch.global_spec_verify_tier_num_tokens
            assert vector == [tier for tier in tiers for _ in range(4)]
            assert resolve(global_tier_num_tokens=vector) == expected

        batch = ns(is_extend_in_batch=False)
        exchange(enabled, batch=batch, local_tier_num_tokens=-1 if rank == 11 else 12)
        assert batch.global_spec_verify_tier_num_tokens[11] == -1
        assert resolve(global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens) is None

        def unexpected(*args, **kwargs):
            raise AssertionError("Prefill or a disabled planner emitted an extra collective")

        scope["all_gather_single"] = unexpected
        batch = ns(is_extend_in_batch=True, global_spec_verify_tier_num_tokens=[0])
        exchange(enabled, batch=batch, local_tier_num_tokens=0)
        assert batch.global_spec_verify_tier_num_tokens is None
        batch = ns(is_extend_in_batch=False, global_spec_verify_tier_num_tokens=[0])
        exchange(ns(_dp_tier_gather_enabled=False), batch=batch, local_tier_num_tokens=0)
        assert batch.global_spec_verify_tier_num_tokens == [0]
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("planner", "distributed_utils", "rendezvous"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    raw = args.planner.read_bytes()
    assert sha256(raw).hexdigest() == PLANNER_SHA
    assert sha256(args.distributed_utils.read_bytes()).hexdigest() == DISTRIBUTED_UTILS_SHA
    torch.set_num_threads(1)
    multiprocessing.start_processes(worker, args=(str(args.rendezvous), raw.decode()), nprocs=WORLD_SIZE,
                                    start_method="fork", join=True)
    print(json.dumps({"scope": "Isolated local CPU Gloo with native planner functions and explicit logical DP4×TP4 inputs.",
                      "gloo_ranks": WORLD_SIZE, "collective_cases_per_rank": len(CASES) + 1,
                      "prefill_and_disabled_cases_per_rank": 2, "all_rank_checks_passed": True,
                      "planner_sha256": PLANNER_SHA, "distributed_utils_sha256": DISTRIBUTED_UTILS_SHA}, indent=2))
