"""Measure cold Prefill width with actual TP4 query and WO_A weight paths."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from probe_compact_attention_return import GROUP_COUNT, LOCAL_GROUPS, GROUP_WIDTH, OUTPUT_WIDTH, load_wo_a, project_output
from probe_local_query_rope import rms, rotate
from probe_prefill_wqb_local_rows import BAND, INPUT, load_projection, pack, project
from probe_sparse_prefill_layout import HEAD_DIM, HEADS, TOPK, TP_SIZE, make_data, prepare
from probe_sparse_prefill_pipeline import Exchange, baseline, measure, parity


LAYER = 19


def phases(end, rows, rope_dim):
    positions = torch.arange(end - rows, end, dtype=torch.float32)
    steps = torch.arange(0, rope_dim, 2, dtype=torch.float32)
    angles = positions[:, None] * torch.pow(10000, -steps / rope_dim)[None, :]
    return tuple(values.repeat_interleave(2, dim=-1).view(rows, 1, 1, rope_dim).to(torch.bfloat16).npu()
                 for values in (angles.cos(), angles.sin()))


def examine(ops, model, rank, rows, end, ratio, trials, storage_parity):
    assert rows % TP_SIZE == 0 and end >= rows
    local_rows = rows // TP_SIZE
    cut = slice(rank * local_rows, (rank + 1) * local_rows)
    raw_index = (model / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(raw_index)["weight_map"]
    raw, scales = load_projection(model, index, LAYER)
    band = slice(rank * BAND, (rank + 1) * BAND)
    head_weights = pack(raw[band], scales[band])
    query_weights = pack(raw, scales)
    ow = load_wo_a(model, index, rank)
    device = ow.device
    inputs = torch.randn((rows, INPUT), dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(20171017)).to(device)
    sink = torch.linspace(-1, 1, steps=HEADS * TP_SIZE, dtype=torch.float32, device=device)
    ones = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos, sin = phases(end, rows, 64)
    inverse_sin = -sin
    data = make_data(end, ratio, torch.Generator().manual_seed(end + ratio))
    available = (torch.arange(end - rows + 1, end + 1, dtype=torch.int32, device=device) // ratio).unsqueeze(1)
    target = torch.arange(TOPK, dtype=torch.int32, device=device).unsqueeze(0)
    sampled = target * available // TOPK
    indices = torch.where(available >= TOPK, sampled, torch.where(target < available, target, -1))
    data["cmp_sparse_indices"] = indices[cut, None, :].contiguous()
    call, _ = prepare(ops, data, sink, local_rows, HEADS * TP_SIZE, end - rows + cut.stop, ratio)
    exchange = Exchange(local_rows, device)

    weight_items = GROUP_COUNT * OUTPUT_WIDTH * GROUP_WIDTH
    send_items = rows * LOCAL_GROUPS * OUTPUT_WIDTH
    arena = torch.empty(weight_items + send_items, dtype=torch.bfloat16, device=device)
    gathered = arena[:weight_items].view(GROUP_COUNT, OUTPUT_WIDTH, GROUP_WIDTH)
    sender = arena[weight_items:].view(TP_SIZE, local_rows, LOCAL_GROUPS, OUTPUT_WIDTH)
    compact_out = torch.empty((rows, LOCAL_GROUPS, OUTPUT_WIDTH), dtype=torch.bfloat16, device=device)

    def query(value, weights, heads, qcos, qsin):
        q = project(value, weights).view(-1, heads, HEAD_DIM)
        q = rms(q, ones, 1e-20)
        rotate(q, None, qcos, qsin, 448)
        return q

    def head_path(value):
        attention = baseline(ops, query(value, head_weights, HEADS, cos, sin), call, exchange)
        rotate(attention, None, cos, inverse_sin, 448)
        return project_output(attention, ow)

    def local_path(value):
        q = query(value[cut], query_weights, TP_SIZE * HEADS, cos[cut], sin[cut])
        wide, _ = ops.sparse(q, **call)
        exchange.send_back(wide)
        attention = exchange.returned.view(rows, HEADS, HEAD_DIM)
        rotate(attention, None, cos, inverse_sin, 448)
        return project_output(attention, ow)

    def compact_path(value):
        q = query(value[cut], query_weights, TP_SIZE * HEADS, cos[cut], sin[cut])
        wide, _ = ops.sparse(q, **call)
        dist.all_gather_into_tensor(gathered, ow)
        rotate(wide, None, cos[cut], inverse_sin[cut], 448)
        bands = wide.view(local_rows, GROUP_COUNT, GROUP_WIDTH)
        for peer in range(TP_SIZE):
            columns = slice(peer * LOCAL_GROUPS, (peer + 1) * LOCAL_GROUPS)
            sender[peer].copy_(project_output(bands[:, columns], gathered[columns]))
        dist.all_to_all_single(compact_out, sender.view_as(compact_out))
        return compact_out

    paths = {"head_exchange": head_path, "local_query": local_path, "compact_return": compact_path}
    checks = []
    for value in (inputs, -inputs):
        expected = head_path(value).clone()
        torch.npu.synchronize()
        checked = {}
        for key, fn in paths.items():
            if key == "head_exchange":
                continue
            if storage_parity:
                actual = fn(value)
                torch.npu.synchronize()
                same = torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
                max_abs = 0.0 if same else (actual.float() - expected.float()).abs().max().item()
                checked[key] = {"bitwise_equal": same, "max_abs_error": max_abs}
            else:
                checked[key] = parity(fn, value, expected)
        checks.append(checked)
    timings = {key: [] for key in paths}
    for i in range(trials):
        order = list(paths)
        if i % 2:
            order.reverse()
        for key in order:
            timings[key].append(measure(paths[key], inputs))
    return {
        "rank": rank, "prefix_end": end, "query_rows": rows, "local_query_rows": local_rows, "ratio": ratio,
        "model_index_sha256": sha256(raw_index).hexdigest(), "compared_outputs": checks, "timing": timings,
        "comparison_storage_bits": storage_parity,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extension", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rows", type=int, choices=(4096, 8192, 10240, 12288, 16384), required=True)
    p.add_argument("--endpoint", type=int, required=True)
    p.add_argument("--ratio", type=int, choices=(1, 2), default=2)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--storage-parity", action="store_true")
    args = p.parse_args()
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    torch.npu.set_device(rank)
    torch.npu.init()
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(args.extension))
        with torch.inference_mode():
            result = examine(torch.ops.sglang_v41_a3_g4, Path("/model"), rank,
                             args.rows, args.endpoint, args.ratio, args.trials, args.storage_parity)
        result["extension_sha256"] = sha256(args.extension.read_bytes()).hexdigest()
        result["torch_npu"] = torch_npu.__version__
        path = args.output / f"rank-{rank}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()
