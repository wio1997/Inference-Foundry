"""Exercise PR 3011's packaged draft DispatchFFNCombine binding on Ascend A3."""

import json
import os

import torch
import torch.distributed as dist
import torch_npu

from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, route, weights


# The pinned model contains 128 draft experts over 16 ranks, with top-3 routing.
LOCAL_EXPERTS = 8
TOP_K = 3
CLAMP = 10.0


def check(dispatch, rank, world, device, communicator, rows, banks):
    ids, live = route(rank, rows, world, LOCAL_EXPERTS, TOP_K)
    probabilities = torch.arange(1, TOP_K + 1, dtype=torch.float32) / sum(range(1, TOP_K + 1))
    weights = (probabilities[None] * live[:, None]).to(device)
    indices = ids.to(device)
    active = live.to(device)
    tokens = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    up, down, scale_up, scale_down = banks

    def fill(offset):
        values = torch.tensor((0.25, 1, 2, 8, 16), dtype=torch.float32)
        selected = values[(torch.arange(rows) + rank + offset) % len(values)]
        tokens[:, 0].copy_(selected.to(device=device, dtype=torch.bfloat16))
        gate = (selected[:, None] * (ids % 4 + 2) * 0.25).clamp(max=CLAMP)
        return (torch.nn.functional.silu(gate) * selected.clamp(max=CLAMP)[:, None] * probabilities).sum(dim=1)

    def forward():
        # The canonical model passes this group size as a distinct ACLNN argument.
        return dispatch(tokens, up, down, indices.clone(), scale_up, scale_down,
                        weights, active, communicator, rows * world * TOP_K, CLAMP, world)

    def compare(output, reference, phase):
        actual = output.cpu().float()[live]
        expected = reference[live]
        failed = None
        try:
            assert torch.count_nonzero(actual[:, 1:]).item() == 0, "Unexpected nonzero hidden channels"
            torch.testing.assert_close(actual[:, 0], expected, rtol=0.045, atol=0.04)
        except AssertionError as exc:
            failed = str(exc)
            print(json.dumps({
                "rank": rank, "rows": rows, "phase": phase,
                "actual_first_channel": actual[:, 0].tolist(), "expected_first_channel": expected.tolist(),
                "error": failed,
            }), flush=True)
        rank_rejections = torch.tensor([failed is not None], dtype=torch.int32, device=device)
        dist.all_reduce(rank_rejections)
        if rank_rejections.item():
            raise AssertionError(failed or "Another EP rank failed the draft binding reference")
        return (actual[:, 0] - expected).abs().max().item() if live.any() else 0.0

    expected = fill(0)
    error_eager = compare(forward(), expected, "eager")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    stream.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = forward()
    torch.npu.current_stream().wait_stream(stream)
    errors = []
    for offset in (1, 2, 3, 4):
        expected = fill(offset)
        graph.replay()
        torch.npu.synchronize()
        errors.append(compare(output, expected, f"replay-{offset}"))
    print(json.dumps({
        "rank": rank, "world": world, "rows": rows, "active_rows": int(live.sum()),
        "local_experts": LOCAL_EXPERTS, "top_k": TOP_K,
        "eager_max_abs": error_eager, "replay_max_abs": errors,
    }), flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    from xllm_kernel import _ascendc_opp  # noqa: F401

    device = torch.device("npu", rank)
    assert torch.npu.get_device_name(rank) == "Ascend910_9382"
    assert torch.ops.xllm_kernel.has_dispatch_ffn_combine()
    dist.init_process_group("hccl")
    world = dist.get_world_size()
    assert world == 4
    initialized = torch.ones(1, dtype=torch.int32, device=device)
    dist.all_reduce(initialized)
    assert initialized.item() == world
    communicator = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
    torch.npu.config.allow_internal_format = True
    up, down, scale_up, scale_down = weights(rank, device, nz=True, local_experts=LOCAL_EXPERTS)
    banks = (up, down, scale_up.reshape(LOCAL_EXPERTS, 2 * INTERMEDIATE),
             scale_down.reshape(LOCAL_EXPERTS, HIDDEN))
    with torch.inference_mode():
        dispatch = torch.ops.xllm_kernel.dispatch_ffn_combine
        for rows in (5, 20):
            check(dispatch, rank, world, device, communicator, rows, banks)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
