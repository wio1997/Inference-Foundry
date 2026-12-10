"""Check xLLM routed W8A8 dispatch against an analytic EP16 fixture."""

import argparse
from hashlib import sha256
import json
from math import exp
import os
from pathlib import Path
from statistics import median
import sys


EP = 16
PER_RANK = 24
EXPERTS = EP * PER_RANK
HIDDEN = 5120
INTERMEDIATE = 2304
TOPK = 6
ROW_COUNTS = (32, 20, 5)
AMPLITUDES = (6.0, 16.0, 24.0, -6.0)
FRACTAL_NZ = 29


def active_row(rank, row, rows):
    return rank % 4 != 3 and row != rows - 1


def expert_for(rank, row, route):
    return (rank * 37 + row * 11 + route * 53) % EXPERTS


def expected_counts(rows, route_width=TOPK):
    total = [0] * EXPERTS
    for rank in range(EP):
        for row in range(rows):
            if active_row(rank, row, rows):
                for route in range(route_width):
                    total[expert_for(rank, row, route)] += 1
    return total


def swiglu(value, clamp_enabled):
    gate = min(value, 10.0) if clamp_enabled else value
    linear = max(-10.0, min(value, 10.0)) if clamp_enabled else value
    return gate * linear / (1.0 + exp(-gate))


def create_weights(torch, torch_npu, layout, device, experts=PER_RANK):
    gate_up = torch.zeros((experts, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    down = torch.zeros((experts, INTERMEDIATE, HIDDEN), dtype=torch.int8, device=device)
    gate_up[:, 0, 0] = 1
    gate_up[:, 0, INTERMEDIATE] = 1
    down[:, 0, 0] = 1
    gate_scales = torch.ones((experts, 2 * INTERMEDIATE), dtype=torch.float32, device=device)
    down_scales = torch.ones((experts, HIDDEN), dtype=torch.float32, device=device)
    packed_gate = torch_npu.npu_format_cast(gate_up, FRACTAL_NZ)
    packed_down = torch_npu.npu_format_cast(down, FRACTAL_NZ)
    if layout == "per-expert":
        views = []
        for packed in (packed_gate, packed_down):
            expert_views = [packed.select(0, index) for index in range(experts)]
            storage_pointer = packed.untyped_storage().data_ptr()
            assert all(view.untyped_storage().data_ptr() == storage_pointer for view in expert_views)
            assert all(view.storage_offset() == index * view.numel()
                       for index, view in enumerate(expert_views))
            views.append(expert_views)
        return views[0], list(gate_scales.unbind()), views[1], list(down_scales.unbind())
    return [packed_gate], [gate_scales], [packed_down], [down_scales]


def check_case(torch, dist, op, rank, device, group, inputs, weights, rows, clamp_enabled, route_width):
    rows_x = inputs[:rows].contiguous()
    routes = torch.tensor([[expert_for(rank, row, j) for j in range(route_width)] for row in range(rows)],
                          dtype=torch.int32, device=device)
    active = torch.tensor([active_row(rank, row, rows) for row in range(rows)], dtype=torch.bool, device=device)
    route_weights = torch.zeros((rows, route_width), dtype=torch.float32, device=device)
    route_weights[:, :TOPK] = 1 / TOPK

    def invoke():
        return op.dispatch(rows_x, routes, *weights, route_weights, active, group, rank)

    out, counts = invoke()
    torch.npu.synchronize()
    begin = rank * PER_RANK
    assert counts.cpu().tolist() == expected_counts(rows, route_width)[begin:begin + PER_RANK]
    errors = []
    for row, value in enumerate(out[:, 0].float().cpu().tolist()):
        if not active_row(rank, row, rows):
            continue
        reference = swiglu(AMPLITUDES[row % len(AMPLITUDES)], clamp_enabled)
        error = abs(reference - value)
        assert error <= max(0.5, 0.02 * abs(reference)), (rows, rank, row, value, reference)
        errors.append(error)
    assert not torch.count_nonzero(out[active, 1:]).item()

    timings = []
    for _ in range(5):
        dist.barrier()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(4):
            invoke()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / 4)
    return {"rows": rows, "route_width": route_width, "active": len(errors),
            "max_active_absolute_error": max(errors, default=0),
            "median_device_stream_ms": median(timings)}


def run(args):
    import torch
    import torch.distributed as dist
    import torch_npu

    torch_npu.npu.config.allow_internal_format = True
    vendor = args.vendor.resolve(strict=True)
    opp_paths = os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep)
    assert vendor in {Path(path).resolve() for path in opp_paths if path}
    binding = args.binding.resolve(strict=True)
    sys.path.insert(0, str(binding.parent))
    import task18_compact_dispatch_probe as op

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == EP and dist.get_rank() == rank
    ep = dist.distributed_c10d._get_default_group()
    group = ep._get_backend(device).get_hccl_comm_name(rank)
    assert op.available()
    inputs = torch.zeros((max(ROW_COUNTS), HIDDEN), dtype=torch.bfloat16, device=device)
    inputs[:, 0] = torch.tensor([AMPLITUDES[i % len(AMPLITUDES)] for i in range(max(ROW_COUNTS))],
                                dtype=torch.bfloat16, device=device)
    weights = create_weights(torch, torch_npu, args.layout, device)
    assert all(torch_npu.get_npu_format(weight) == FRACTAL_NZ for weight in weights[0] + weights[2])
    libraries = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if "libcust_opapi.so" in line]
    assert any(Path(name).resolve(strict=True).is_relative_to(vendor) for name in libraries)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for rows in ROW_COUNTS:
        case = check_case(torch, dist, op, rank, device, group, inputs, weights, rows, args.clamp10, args.route_width)
        (args.output / f"rank-{rank:02}-rows-{rows}.json").write_text(
            json.dumps(case, indent=2) + "\n"
        )
        cases.append(case)
    (args.output / f"rank-{rank:02}.json").write_text(json.dumps({
        "rank": rank, "weight_layout": args.layout, "clamp10": args.clamp10, "cases": cases,
        "binding_sha256": sha256(binding.read_bytes()).hexdigest(),
        "scope": "Synthetic routed W8A8 weights on EP16. Stream timing is diagnostic and not serving TPS.",
    }, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("binding", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=("packed", "per-expert"), default="packed")
    parser.add_argument("--clamp10", action="store_true")
    parser.add_argument("--route-width", type=int, choices=(TOPK, 8), default=TOPK)
    run(parser.parse_args())
