"""Compare full query QLI with four query partitions followed by an all-gather."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from qli_query_rows import build_local_qli_metadata, call_local_qli, plan_query_rows


DEFAULT_ROWS = 12288
END = 61440
HEADS = 32
DIM = 128
RANKS = 4


def gather(part, total_rows):
    output = part.new_empty((total_rows, *part.shape[1:]))
    dist.all_gather_into_tensor(output, part.contiguous())
    return output


def test(ops, rank, device, ratio, end, total_rows, direct_only):
    full = plan_query_rows(total_rows, end, 0, 1, ratio)
    local = plan_query_rows(total_rows, end, rank, RANKS, ratio)
    gen = torch.Generator().manual_seed(987238)
    pages = (end + 127) // 128
    key = torch.randint(-127, 128, (pages, 128 // ratio, 1, DIM), dtype=torch.int8, generator=gen).to(device)
    scale = torch.full((pages, 128 // ratio, 1, 1), 0.022, dtype=torch.float16, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)

    def inputs():
        q = torch.randint(-120, 121, (total_rows, HEADS, DIM), dtype=torch.int8, generator=gen).to(device)
        qscale = torch.full((total_rows, HEADS), 0.018, dtype=torch.float16, device=device)
        weight = (torch.randn((total_rows, HEADS), generator=gen) * .04).to(device, torch.float16)
        return q, qscale, weight

    q1, q2 = inputs(), inputs()
    local_meta = build_local_qli_metadata(ops, local, device)
    full_meta = build_local_qli_metadata(ops, full, device)
    torch.npu.synchronize()

    def execute(plan, meta, mode, values, candidates=None):
        return call_local_qli(ops, plan, *values, key, scale, table, meta, mode=mode,
                              candidates=candidates, topk=512)

    checks, durations = {}, {}
    full_candidates = None
    for mode in ((3,) if direct_only else (1, 2, 3)):
        q = q1 if mode == 1 else q2
        candidates = full_candidates if mode == 2 else None
        expected, published = execute(full, full_meta, mode, q, candidates)
        actual, proposed = execute(local, local_meta, mode, q, candidates)
        restored = gather(actual, total_rows)
        checks[f"mode_{mode}_selected"] = torch.equal(expected, restored)
        if mode == 1:
            full_candidates = published
            checks["mode_1_candidates"] = torch.equal(full_candidates, gather(proposed, total_rows))
        names = ("full", "sharded_with_gather")
        durations[str(mode)] = {name: [] for name in names}
        for trial in range(8):
            for name in names[::(-1 if trial % 2 else 1)]:
                dist.barrier()
                torch.npu.synchronize()
                a = torch.npu.Event(enable_timing=True)
                b = torch.npu.Event(enable_timing=True)
                a.record()
                if name == "full":
                    execute(full, full_meta, mode, q, candidates)
                else:
                    values, proposed = execute(local, local_meta, mode, q, candidates)
                    gather(values, total_rows)
                    if mode == 1:
                        gather(proposed, total_rows)
                b.record()
                b.synchronize()
                durations[str(mode)][name].append(a.elapsed_time(b))
    return {"rank":rank,"ratio":ratio,"global_end":end,"total_rows":total_rows,"local_rows":local.rows,
            "correctness":checks,"device_ms":durations}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extension", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ratio", choices=(1, 2), type=int, required=True)
    p.add_argument("--endpoint", type=int, default=END, choices=(END, 131072, 262144))
    p.add_argument("--rows", type=int, default=DEFAULT_ROWS, choices=(12288, 16384))
    p.add_argument("--direct-only", action="store_true")
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.npu.device_count() == RANKS and int(os.environ["WORLD_SIZE"]) == RANKS
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch.npu.init()
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        torch.ops.load_library(str(args.extension))
        with torch.inference_mode():
            result = test(torch.ops.sglang_v41_a3_g4, rank, torch.device("npu", rank), args.ratio,
                          args.endpoint, args.rows, args.direct_only)
        result["extension_sha256"] = sha256(args.extension.read_bytes()).hexdigest()
        result["torch_npu"] = torch_npu.__version__
        name = args.output / f"rank-{rank}.json"
        name.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()
        assert all(result["correctness"].values()), result["correctness"]
    finally:
        dist.destroy_process_group()
