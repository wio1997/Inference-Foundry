"""EP16 correctness and device timing probe for the empty-peer FuseEP epilogue."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


WORLD = 16
E = 25
K = 6
ROWS = 2048
WIDTH = 5120
INTERMEDIATE = 2304


def route(rank, token, slot):
    return (rank * 37 + token * 6 + slot * 71) % (WORLD * E)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["stock", "peer_v1"], required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD
    assert os.environ.get("SGLANG_DSV41_FUSED_PREFILL_WORKSPACE_CACHE") == "0"
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    dev = torch.device("npu", rank)
    torch.ops.load_library(str(args.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == args.provider.resolve()
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    group = dist.group.WORLD
    name = group._get_backend(dev).get_hccl_comm_name(rank)
    try:
        m = ROWS if rank < 4 else 0
        expected = [0] * (WORLD * E)
        for source in range(4):
            for token in range(ROWS):
                for slot in range(K):
                    expected[route(source, token, slot)] += 1
        assert sum(expected) == 4 * ROWS * K
        by_owner = [sum(expected[i:i + E]) for i in range(0, WORLD * E, E)]
        capacity = max(by_owner)
        assert 2048 <= capacity <= 4096 and all(n > 2048 for n in by_owner)
        local_expected = expected[rank * E:(rank + 1) * E]

        x = torch.zeros((m, WIDTH), dtype=torch.bfloat16, device=dev)
        x[:, :4] = torch.tensor([1.0, -0.5, 0.75, 2.0], device=dev)
        x[:, 0] *= 1 + (torch.arange(m, device=dev) % 5) / 4
        ids = torch.tensor([[route(rank, token, slot) for slot in range(K)] for token in range(m)],
                           dtype=torch.int32, device=dev).reshape(m, K)
        probs = torch.full((m, K), 1 / K, dtype=torch.float32, device=dev)
        active = torch.ones((m,), dtype=torch.bool, device=dev)
        w1 = torch.zeros((E, WIDTH, INTERMEDIATE * 2), dtype=torch.int8, device=dev)
        w1[:, :4, :4] = 12 + rank % 3
        w1[:, :4, INTERMEDIATE:INTERMEDIATE + 4] = 3
        w1 = torch_npu.npu_format_cast(w1, 29)
        w2 = torch.zeros((E, INTERMEDIATE, WIDTH), dtype=torch.int8, device=dev)
        w2[:, :4, :4] = 2 + rank % 5
        w2 = torch_npu.npu_format_cast(w2, 29)
        s1 = torch.full((E, INTERMEDIATE * 2), 0.015625, dtype=torch.float32, device=dev)
        s2 = torch.full((E, WIDTH), 0.03125, dtype=torch.float32, device=dev)
        s1 = s1.view(torch.int32).to(torch.int64).flatten()
        s2 = s2.view(torch.int32).to(torch.int64).flatten()
        out = torch.zeros_like(x)
        counts = torch.empty((E,), dtype=torch.int32, device=dev)

        def call():
            torch.ops.sglang_dsv41_fused.dispatch(
                x, [w1], [w2], ids, [s1], [s2], probs, name, capacity, 10., WORLD, active, out, counts,
            )

        torch.npu.synchronize()
        dist.barrier()
        for _ in range(3):
            call()
        torch.npu.synchronize()
        times = []
        for _ in range(8):
            dist.barrier()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            call()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        cpu = out.cpu()
        assert torch.isfinite(cpu).all()
        if m:
            assert torch.count_nonzero(cpu[:, :4]) == m * 4
            assert torch.count_nonzero(cpu[:, 4:]) == 0
        assert counts.cpu().tolist() == local_expected
        digest = hashlib.sha256(cpu.view(torch.uint16).contiguous().numpy().tobytes()).hexdigest()
        report = {"variant": args.variant, "rank": rank, "source_rows": m,
                  "local_received_rows": by_owner[rank], "capacity": capacity,
                  "route_counts": local_expected, "output_sha256": digest, "device_ms": times}
        with (args.output / f"rank{rank}.json").open("x") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
