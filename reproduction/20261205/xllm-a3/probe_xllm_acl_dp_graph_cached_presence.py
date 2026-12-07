"""Exercise the candidate's actual cache-agreement methods over xLLM DP/HCCL."""
from __future__ import annotations

import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from xllm.python import distributed
from xllm_kernel import initialize
from xllm_kernel.ops.collectives import HCCL_OPERATIONS


def load_methods(path):
    source = path.read_bytes()
    tree = ast.parse(source)
    runner, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DecodeAclGraphRunner")
    chosen = {"_synchronize_dp_graph_key", "_synchronize_dp_graph_presence"}
    methods = [node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name in chosen]
    assert len(methods) == 2
    module = ast.parse("from __future__ import annotations")
    module.body.extend(methods)
    scope = {"torch": torch, "dist": dist}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return sha256(source).hexdigest(), scope


digest, methods = load_methods(Path(sys.argv[1]))
rank, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
assert size == 4
device = f"npu:{rank}"
torch.npu.set_device(rank)
initialize(device="npu", operations=HCCL_OPERATIONS)
distributed.init_process_group("dp", "127.0.0.1", 29539, rank, size, device, rank, size, 0)
input_ids = torch.zeros(20, dtype=torch.int32, device=device)
graph_key = methods["_synchronize_dp_graph_key"]
graph_presence = methods["_synchronize_dp_graph_presence"]


def runner(fuse):
    return SimpleNamespace(
        dp_size=size, _dp_graph_variants={}, _graphs={},
        _fuse_dp_graph_presence=fuse, _previous_dp_graph_variants=None,
    )


def step(state, local_key, allow=True):
    key, agreed = graph_key(state, local_key, input_ids, allow_cached_presence=allow)
    recapture = not agreed and graph_presence(state, key, input_ids)
    if recapture:
        state._graphs[key] = object()
    return key, agreed, recapture


state = runner(True)
key_a = ("dsa-request", 20, 512)
key_b = ("dsa-request", 20, 1024) if rank == 2 else key_a
key, agreed, recapture = step(state, key_a)
assert not agreed and recapture
assert step(state, key_a) == (key, True, False)

if rank == 1:
    state._graphs.pop(key)
assert step(state, key_a) == (key, False, True)
assert step(state, key_a) == (key, True, False)

second_key, agreed, recapture = step(state, key_b)
assert not agreed and recapture and second_key != key
assert step(state, key_b) == (second_key, True, False)

if rank == 0:
    stale = (11, 12, 13, 14)
    state._previous_dp_graph_variants = stale
    state._graphs[(*key_b, stale)] = object()
assert step(state, key_b) == (second_key, False, False)
assert step(state, key_b, allow=(rank != 3)) == (second_key, False, False)
assert step(state, key_b) == (second_key, True, False)

states = [runner(False), runner(True), runner(True), runner(False)]
samples = [[], []]
for state in states:
    for _ in range(10):
        step(state, key_a)
    for _ in range(40):
        started = perf_counter_ns()
        _, agreed, recapture = step(state, key_a)
        samples[int(state._fuse_dp_graph_presence)].append((perf_counter_ns()-started)/1e6)
        assert not recapture and agreed == state._fuse_dp_graph_presence
assert all(len(result) == 80 for result in samples)
receipt = {
    "rank": rank, "world_size": size,
    "candidate_sha256": digest, "torch_npu": torch_npu.__version__,
    "cache_transitions_passed": 9,
    "ms_median_original_two_collectives": median(samples[0]),
    "ms_median_cached_one_collective": median(samples[1]),
    "samples_per_path": len(samples[0]),
}
print(json.dumps(receipt), flush=True)
