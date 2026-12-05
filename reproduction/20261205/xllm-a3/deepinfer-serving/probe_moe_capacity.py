"""Check the effect of fused W8A8 MoE receive capacity on a small A3 batch."""

import json
import os
import time
from datetime import timedelta
from pathlib import Path

from deepinfer.ascend_910c.extensions.bootstrap import load_runtime

# CANN must see the custom OPP paths before torch-npu initializes the device.
torch_npu = load_runtime()

import torch
import torch.distributed as dist

from deepinfer.ascend_910c.ops.fused_moe import DispatchFFNCombine


@torch.inference_mode()
def main() -> None:
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != 16:
        raise ValueError("Use the same 16-rank A3 EP group as the failing run")

    checkpoint = json.loads(Path("/model/config.json").read_bytes())
    config = checkpoint.get("text_config", checkpoint)
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"]
    local_experts, remainder = divmod(config["n_routed_experts"], world_size)
    if remainder:
        raise ValueError("The checkpoint does not divide its experts evenly across ranks")
    top_k = config["num_experts_per_tok"]

    gate_up = torch_npu.npu_format_cast(torch.ones((local_experts, hidden, 2 * intermediate), dtype=torch.int8, device=device), 29)
    down = torch_npu.npu_format_cast(torch.ones((local_experts, intermediate, hidden), dtype=torch.int8, device=device), 29)
    gate_up_scale = torch.full((local_experts, 2 * intermediate), 1 / 256, dtype=torch.float32, device=device)
    down_scale = torch.full((local_experts, hidden), 1 / 256, dtype=torch.float32, device=device)
    activation = torch.full((1, hidden), 0.125, dtype=torch.bfloat16, device=device)
    selected_ranks = (torch.arange(top_k, device=device, dtype=torch.int32) + rank) % world_size
    expert_ids = (selected_ranks * local_experts).unsqueeze(0)
    probabilities = torch.full((1, top_k), 1 / top_k, dtype=torch.float32, device=device)
    expected = None
    for capacity in (65536, 98304):
        operator = DispatchFFNCombine(gate_up, down, gate_up_scale, down_scale,
                                      dist.group.WORLD, max_output_size=capacity)
        dist.barrier()
        print(json.dumps({"rank": rank, "capacity": capacity, "event": "begin"}), flush=True)
        started = time.monotonic()
        output = operator(activation, expert_ids, probabilities, gate_up, down)
        torch.npu.synchronize()
        output = output.cpu()
        if not torch.isfinite(output).all() or not output.abs().any():
            raise ValueError("Synthetic MoE probe must produce finite, nonzero outputs")
        if expected is not None:
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        expected = output
        print(json.dumps({"rank": rank, "capacity": capacity, "event": "done",
                          "seconds": time.monotonic() - started}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
