"""Compare TP4 full-width return against WoA before the return exchange."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from safetensors import safe_open

from probe_local_query_rope import phases, rms, rotate
from probe_prefill_wqb_local_rows import INPUT, load_projection, pack, project
from probe_sparse_prefill_layout import ENDPOINTS, HEAD_DIM, HEADS, LOCAL_ROWS, ROWS, TP_SIZE, make_data, prepare
from probe_sparse_prefill_pipeline import Exchange, measure, parity


GROUP_COUNT = 8
LOCAL_GROUPS = GROUP_COUNT // TP_SIZE
GROUP_WIDTH = 4096
OUTPUT_WIDTH = 1024
LAYER = 19


def load_wo_a(model, index, rank):
    name = f"layers.{LAYER}.attn.wo_a.weight"
    with safe_open(model / index[name], framework="pt", device="cpu") as checkpoint:
        entries = checkpoint.get_slice(name)
        assert entries.get_shape() == [GROUP_COUNT * OUTPUT_WIDTH, GROUP_WIDTH]
        width = LOCAL_GROUPS * OUTPUT_WIDTH
        weight = entries[rank * width:(rank + 1) * width]
    assert weight.dtype == torch.bfloat16
    return weight.contiguous().view(LOCAL_GROUPS, OUTPUT_WIDTH, GROUP_WIDTH).npu()


def project_output(values, weight):
    return torch.einsum("tgd,grd->tgr", values.view(values.shape[0], weight.shape[0], GROUP_WIDTH), weight)


def difference(left, right):
    assert left.shape == right.shape
    different = torch.count_nonzero(left != right).item()
    return {"different_values": different, "values": left.numel(),
            "max_abs_error": (left.float() - right.float()).abs().max().item() if different else 0.0}


def compare(ops, model, rank, endpoint, ratio, trials, diagnose_numerics, exact_bands):
    index_raw = (model / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(index_raw)["weight_map"]
    wqb = pack(*load_projection(model, index, LAYER))
    partial_weight = load_wo_a(model, index, rank)
    gathered_weight = partial_weight.new_empty((GROUP_COUNT, OUTPUT_WIDTH, GROUP_WIDTH))
    rng = torch.Generator().manual_seed(297459)
    inputs = torch.randn((ROWS, INPUT), dtype=torch.bfloat16, generator=rng).npu()
    sink = torch.linspace(-1.0, 1.0, steps=HEADS * TP_SIZE, device=inputs.device)
    ones = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=inputs.device)
    cos, sin = phases(endpoint, 64)
    inverse_sin = -sin
    start = rank * LOCAL_ROWS
    local = slice(start, start + LOCAL_ROWS)
    local_cos, local_sin, local_inverse_sin = cos[local], sin[local], inverse_sin[local]
    data = make_data(endpoint, ratio, torch.Generator().manual_seed(endpoint + ratio))
    data["cmp_sparse_indices"] = data["cmp_sparse_indices"][local].contiguous()
    call, _ = prepare(ops, data, sink, LOCAL_ROWS, HEADS * TP_SIZE,
                       endpoint - ROWS + start + LOCAL_ROWS, ratio)
    original = Exchange(LOCAL_ROWS, inputs.device)
    packed = inputs.new_empty((TP_SIZE, LOCAL_ROWS, LOCAL_GROUPS, OUTPUT_WIDTH))
    returned = torch.empty_like(packed)
    comm = torch.npu.Stream(device=inputs.device)

    def sparse(value):
        q = project(value[local], wqb).view(LOCAL_ROWS, TP_SIZE * HEADS, HEAD_DIM)
        q = rms(q, ones, 1e-20)
        rotate(q, None, local_cos, local_sin, 448)
        return ops.sparse(q, **call)[0]

    def full_return(value):
        original.send_back(sparse(value))
        exchanged = original.returned.view(ROWS, HEADS, HEAD_DIM)
        rotate(exchanged, None, cos, inverse_sin, 448)
        return project_output(exchanged, partial_weight).flatten(1)

    def compress_return(wide):
        rotate(wide, None, local_cos, local_inverse_sin, 448)
        reduced = project_output(wide, gathered_weight)
        packed.copy_(reduced.view(LOCAL_ROWS, TP_SIZE, LOCAL_GROUPS, OUTPUT_WIDTH).permute(1, 0, 2, 3))
        dist.all_to_all_single(returned.view(ROWS, -1), packed.view(ROWS, -1))
        return returned.view(ROWS, LOCAL_GROUPS * OUTPUT_WIDTH)

    def compact_serial(value):
        wide = sparse(value)
        dist.all_gather_into_tensor(gathered_weight, partial_weight)
        return compress_return(wide)

    def compact_overlap(value):
        compute = torch.npu.current_stream(value.device)
        comm.wait_stream(compute)
        with torch.npu.stream(comm):
            dist.all_gather_into_tensor(gathered_weight, partial_weight)
        wide = sparse(value)
        compute.wait_stream(comm)
        return compress_return(wide)

    def banded_return(value, contiguous):
        wide = sparse(value)
        dist.all_gather_into_tensor(gathered_weight, partial_weight)
        rotate(wide, None, local_cos, local_inverse_sin, 448)
        groups = wide.view(LOCAL_ROWS, GROUP_COUNT, GROUP_WIDTH)
        for peer in range(TP_SIZE):
            start = peer * LOCAL_GROUPS
            band = slice(start, start + LOCAL_GROUPS)
            values = groups[:, band]
            if contiguous:
                values = values.contiguous()
            packed[peer].copy_(project_output(values, gathered_weight[band]))
        dist.all_to_all_single(returned.view(ROWS, -1), packed.view(ROWS, -1))
        return returned.view(ROWS, LOCAL_GROUPS * OUTPUT_WIDTH)

    def diagnose(value):
        # Use precisely the same sparse output for all boundaries below.
        wide = sparse(value)
        original.send_back(wide)
        joined = original.returned.view(ROWS, HEADS, HEAD_DIM).clone()
        rotate(joined, None, cos, inverse_sin, 448)
        wide = wide.clone()
        rotate(wide, None, local_cos, local_inverse_sin, 448)
        original.send_back(wide)
        inverse = difference(joined, original.returned.view_as(joined))
        base_projection = project_output(joined, partial_weight)
        batch_width = [difference(base_projection[first:first + LOCAL_ROWS],
                                  project_output(joined[first:first + LOCAL_ROWS], partial_weight))
                       for first in range(0, ROWS, LOCAL_ROWS)]
        dist.all_gather_into_tensor(gathered_weight, partial_weight)
        full_group = project_output(wide, gathered_weight)
        rows = wide.view(LOCAL_ROWS, GROUP_COUNT, GROUP_WIDTH)
        group_width = [difference(full_group[:, first:first + LOCAL_GROUPS],
                                  project_output(rows[:, first:first + LOCAL_GROUPS].contiguous(),
                                                 gathered_weight[first:first + LOCAL_GROUPS]))
                       for first in range(0, GROUP_COUNT, LOCAL_GROUPS)]
        return {"inverse_rope": inverse, "woa_rows_8192_vs_2048": batch_width, "woa_groups_8_vs_2": group_width}

    if diagnose_numerics:
        return {"checkpoint_index_sha256": sha256(index_raw).hexdigest(), "prefix_end": endpoint,
                "rank": rank, "layer": LAYER, "ratio": ratio, "diagnostic": [diagnose(inputs), diagnose(-inputs)]}

    if exact_bands:
        arms = {"full_return": full_return, "banded_contiguous": lambda value: banded_return(value, True),
                "banded_strided": lambda value: banded_return(value, False)}
    else:
        arms = {"full_return": full_return, "compact_serial": compact_serial, "compact_overlap": compact_overlap}
    checks = []
    for value in (inputs, -inputs):
        expected = full_return(value).clone()
        torch.npu.synchronize()
        checks.append({name: parity(function, value, expected) for name, function in arms.items() if name != "full_return"})
    timing = {name: [] for name in arms}
    for trial in range(trials):
        order = list(arms) if trial % 2 == 0 else list(reversed(arms))
        for name in order:
            timing[name].append(measure(arms[name], inputs))
    return {"checkpoint_index_sha256": sha256(index_raw).hexdigest(), "prefix_end": endpoint, "rank": rank,
            "layer": LAYER, "ratio": ratio, "parity": checks, "timing": timing,
            "local_weight_bytes": partial_weight.numel() * partial_weight.element_size(),
            "weight_scratch_bytes": gathered_weight.numel() * gathered_weight.element_size(),
            "return_input_bytes": {"full": ROWS * HEADS * HEAD_DIM * 2, "compact": packed.numel() * packed.element_size()}}


def run(extension, output, endpoint, ratio, trials, diagnose_numerics, exact_bands):
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    torch.npu.set_device(rank)
    torch.npu.init()
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(extension))
        result = compare(torch.ops.sglang_v41_a3_g4, Path("/model"), rank, endpoint, ratio, trials, diagnose_numerics, exact_bands)
        result["extension_sha256"] = sha256(extension.read_bytes()).hexdigest()
        result["torch_npu"] = torch_npu.__version__
        pending = output / f"rank-{rank}.json.next"
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(output / f"rank-{rank}.json")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", type=int, default=65536, choices=ENDPOINTS)
    parser.add_argument("--ratio", type=int, choices=(1, 2), required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--diagnose-numerics", action="store_true")
    parser.add_argument("--exact-bands", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        run(**vars(args))
