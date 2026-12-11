"""Measure WQ_B, SparseFlashMla and actual TP4 exchanges together."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from probe_prefill_wqb_local_rows import BAND, INPUT, load_projection, pack, project
from probe_sparse_prefill_layout import ENDPOINTS, HEAD_DIM, HEADS, LOCAL_ROWS, ROWS, TP_SIZE, make_data, prepare
from probe_sparse_prefill_pipeline import Exchange, baseline, measure, parity


def compare(ops, model, rank, endpoint, ratio, trials):
    index = json.loads((model / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
    weight, scales = load_projection(model, index, 19)
    local = pack(weight[rank * BAND:(rank + 1) * BAND], scales[rank * BAND:(rank + 1) * BAND])
    replicate = pack(weight, scales)
    inputs = torch.randn((ROWS, INPUT), dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(19851)).npu()
    data = make_data(endpoint, ratio, torch.Generator().manual_seed(endpoint + ratio))
    sink = torch.linspace(-1.0, 1.0, steps=HEADS * TP_SIZE, device=inputs.device)
    start = rank * LOCAL_ROWS
    data["cmp_sparse_indices"] = data["cmp_sparse_indices"][start:start + LOCAL_ROWS].contiguous()
    call, _ = prepare(ops, data, sink, LOCAL_ROWS, HEADS * TP_SIZE, endpoint - ROWS + start + LOCAL_ROWS, ratio)
    exchange = Exchange(LOCAL_ROWS, inputs.device)

    def current(value):
        q = project(value, local).view(ROWS, HEADS, HEAD_DIM)
        return baseline(ops, q, call, exchange)

    def local_query(value):
        q = project(value[start:start + LOCAL_ROWS], replicate).view(LOCAL_ROWS, HEADS * TP_SIZE, HEAD_DIM)
        output, _ = ops.sparse(q, **call)
        exchange.send_back(output)
        return exchange.returned.view(ROWS, HEADS, HEAD_DIM)

    checks = []
    for value in (inputs, -inputs):
        expected = current(value).clone()
        torch.npu.synchronize()
        checks.append(parity(local_query, value, expected))
    arms = (("current", current), ("local_query", local_query))
    measurements = {mode: [] for mode, _ in arms}
    for trial in range(trials):
        for mode, function in (arms if trial % 2 == 0 else tuple(reversed(arms))):
            measurements[mode].append(measure(function, inputs))
    return {"prefix_end": endpoint, "ratio": ratio, "wqb_layer": 19,
            "weight_sha256": sha256(weight.numpy().tobytes()).hexdigest(),
            "parity": checks, "timings": measurements}


def run(extension, output, endpoint, ratio, trials):
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    torch.npu.set_device(rank)
    torch.npu.init()
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(extension))
        result = compare(torch.ops.sglang_v41_a3_g4, Path("/model"), rank, endpoint, ratio, trials)
        report = {"rank": rank, "extension_sha256": sha256(extension.read_bytes()).hexdigest(),
                  "torch": torch.__version__, "torch_npu": torch_npu.__version__, **result}
        pending = output / f"rank-{rank}.json.next"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(output / f"rank-{rank}.json")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", type=int, default=65536, choices=ENDPOINTS)
    parser.add_argument("--ratio", type=int, required=True, choices=(1, 2))
    parser.add_argument("--trials", type=int, default=8)
    with torch.inference_mode():
        run(**vars(parser.parse_args()))
