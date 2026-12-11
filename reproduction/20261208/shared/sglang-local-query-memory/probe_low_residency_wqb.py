"""Compare temporary WQ_B collection against the current and replicated projection paths."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from probe_local_query_rope import phases, rms, rotate
from probe_prefill_wqb_local_rows import BAND, INPUT, load_projection, pack, project
from probe_sparse_prefill_layout import HEAD_DIM, HEADS, LOCAL_ROWS, ROWS, TP_SIZE, make_data, prepare
from probe_sparse_prefill_pipeline import Exchange, baseline, measure, parity


def collect_weight(weight, scale, raw_weight, scales):
    # The post-load tensor has the actual INT8 NZ matmul layout and local
    # logical [K, N] extent. HCCL receives dense checkpoint-order [N, K].
    dense = torch_npu.npu_format_cast(weight, 2).T.contiguous()
    dist.all_gather_into_tensor(raw_weight, dense)
    dist.all_gather_into_tensor(scales, scale)
    return torch_npu.npu_format_cast(raw_weight.T.contiguous(), 29), scales


def probe(ops, model, rank, endpoint, ratio, layers, trials):
    index_raw = (model / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(index_raw)["weight_map"]
    pack_device = []
    band = slice(rank * BAND, (rank + 1) * BAND)
    for layer in layers:
        weight, scale = load_projection(model, index, layer)
        pack_device.append((layer, pack(weight, scale), pack(weight[band], scale[band])))
    raw_weight = torch.empty((BAND * TP_SIZE, INPUT), dtype=torch.int8, device="npu")
    scales = torch.empty(BAND * TP_SIZE, dtype=torch.bfloat16, device="npu")

    inputs = torch.randn((ROWS, INPUT), generator=torch.Generator().manual_seed(20171017),
                         dtype=torch.bfloat16).npu()
    sink = torch.linspace(-1.0, 1.0, steps=HEADS * TP_SIZE, device=inputs.device)
    ones = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=inputs.device)
    cos, sin = phases(endpoint, 64)
    start = rank * LOCAL_ROWS
    local = slice(start, start + LOCAL_ROWS)
    data = make_data(endpoint, ratio, torch.Generator().manual_seed(endpoint + ratio))
    data["cmp_sparse_indices"] = data["cmp_sparse_indices"][local].contiguous()
    call, _ = prepare(ops, data, sink, LOCAL_ROWS, HEADS * TP_SIZE,
                       endpoint - ROWS + start + LOCAL_ROWS, ratio)
    exchange = Exchange(LOCAL_ROWS, inputs.device)

    def head_exchange(value, weights):
        projected = project(value, weights).view(ROWS, HEADS, HEAD_DIM)
        projected = rms(projected, ones, 1e-20)
        rotate(projected, None, cos, sin, 448)
        return baseline(ops, projected, call, exchange)

    def local_query(value, weights):
        q = project(value[local], weights).view(LOCAL_ROWS, TP_SIZE * HEADS, HEAD_DIM)
        q = rms(q, ones, 1e-20)
        rotate(q, None, cos[local], sin[local], 448)
        exchange.send_back(ops.sparse(q, **call)[0])
        return exchange.returned.view(ROWS, HEADS, HEAD_DIM)

    cases = []
    for layer, resident, owner in pack_device:
        def streamed(value):
            restored = collect_weight(*owner, raw_weight, scales)
            return local_query(value, restored)

        restored_weight, restored_scale = collect_weight(*owner, raw_weight, scales)
        assert torch.equal(torch_npu.npu_format_cast(restored_weight, 2),
                           torch_npu.npu_format_cast(resident[0], 2))
        assert torch.equal(restored_scale, resident[1])
        del restored_weight, restored_scale
        checks = []
        arms = {
            "head_exchange": lambda value: head_exchange(value, owner),
            "resident": lambda value: local_query(value, resident),
            "streamed": streamed,
        }
        for value in (inputs, -inputs):
            reference = arms["head_exchange"](value).clone()
            torch.npu.synchronize()
            checks.append({name: parity(run, value, reference)
                           for name, run in arms.items() if name != "head_exchange"})
        samples = {name: [] for name in arms}
        samples["collect_weight"] = []
        for trial in range(trials):
            order = list(arms)
            if trial % 2:
                order.reverse()
            for name in order:
                samples[name].append(measure(arms[name], inputs))
            samples["collect_weight"].append(
                measure(lambda _: collect_weight(*owner, raw_weight, scales), inputs))
        cases.append({"layer": layer, "restored_weight_equal": True, "restored_scale_equal": True,
                      "parity": checks, "timing": samples})
    return {
        "rank": rank,
        "prefix_end": endpoint,
        "ratio": ratio,
        "checkpoint_index_sha256": sha256(index_raw).hexdigest(),
        "stream_shared_buffer_bytes": raw_weight.numel() + scales.numel() * scales.element_size(),
        "tests": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default=65536, type=int)
    parser.add_argument("--ratio", default=2, type=int, choices=(1, 2))
    parser.add_argument("--trials", default=8, type=int)
    parser.add_argument("--layers", type=int, nargs="+", default=(19,))
    options = parser.parse_args()
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    torch.npu.set_device(rank)
    torch.npu.init()
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(options.extension))
        with torch.inference_mode():
            result = probe(torch.ops.sglang_v41_a3_g4, Path("/model"), rank, options.endpoint,
                           options.ratio, options.layers, options.trials)
        result["extension_sha256"] = sha256(options.extension.read_bytes()).hexdigest()
        result["torch_npu"] = torch_npu.__version__
        target = options.output / f"rank-{rank}.json"
        pending = target.with_suffix(".json.next")
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(target)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
