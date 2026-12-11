"""Run the actual staged replica gate with four real HCCL ranks."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from stage_local_prefill_query import MODEL_HELPER


def gate(rank, group):
    parallel = SimpleNamespace(tp_rank=rank, attn_tp_group=SimpleNamespace(device_group=group))
    namespace = {"torch": torch, "get_parallel": lambda: parallel,
                 "get_attn_tp_context": lambda: SimpleNamespace(input_scattered=False),
                 "logger": SimpleNamespace(info=lambda fmt, *args: print(fmt % args, flush=True))}
    exec(compile(dedent(MODEL_HELPER), "actual-model-q-lora-gate", "exec"), namespace)
    return namespace["_local_prefill_query_rows"]


def initial_layer():
    return SimpleNamespace(prefill_wq_b=True, use_mega_attention=False, compress_ratio=2,
                           layer_id=19, _prefill_q_lora_replicated=None, _prefill_local_query_hits=0)


def run(output):
    rank = int(os.environ["RANK"])
    assert torch.npu.device_count() == 4 and int(os.environ["WORLD_SIZE"]) == 4
    torch.npu.set_device(rank)
    torch.npu.init()
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        test_gate = gate(rank, dist.group.WORLD)
        rows = slice(rank * 2048, (rank + 1) * 2048)
        backend = SimpleNamespace(local_prefill_query_slice=lambda *unused: rows)
        generator = torch.Generator().manual_seed(981005)
        activations = torch.randn((8192, 1280), dtype=torch.bfloat16, generator=generator).npu()
        activations[0, 0] = 0.0

        matching = initial_layer()
        assert test_gate(matching, backend, None, activations, None) == rows
        assert test_gate(matching, backend, None, activations, None) == rows
        assert matching._prefill_q_lora_replicated and matching._prefill_local_query_hits == 2

        if rank == 3:
            activations.view(torch.int16)[0, 0] = -32768
        mismatch = initial_layer()
        assert test_gate(mismatch, backend, None, activations, None) is None
        assert not mismatch._prefill_q_lora_replicated and mismatch._prefill_local_query_hits == 0
        report = {"rank": rank, "activation_shape": list(activations.shape),
                  "matching_replica_enters": True, "one_signed_zero_mismatch_falls_back": True,
                  "normal_fallback_keeps_local_query_hits_at_zero": True}
        pending = output / f"replica-rank-{rank}.json.next"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(output / f"replica-rank-{rank}.json")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.output)
