"""Compare the 2560-row FuseEP call with two calls inside the qualified row range."""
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
ROWS = 2560
QUALIFIED_ROWS = 2048
ACTIVE_RANKS = 4
WIDTH = 5120
INTERMEDIATE = 2304


def route(rank, token, slot):
    return (rank * 37 + token * 6 + slot * 71) % (WORLD * E)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        m = ROWS if rank < ACTIVE_RANKS else 0

        def expected_routes(begin, end):
            histogram = [0] * (WORLD * E)
            for source in range(ACTIVE_RANKS):
                for token in range(begin, end):
                    for slot in range(K):
                        histogram[route(source, token, slot)] += 1
            assert sum(histogram) == ACTIVE_RANKS * (end - begin) * K
            received = [sum(histogram[i:i + E]) for i in range(0, WORLD * E, E)]
            return max(received), histogram[rank * E:(rank + 1) * E]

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
        def run_piece(begin, end):
            source = x[begin:end]
            capacity, expected = expected_routes(begin, end)
            out = torch.zeros_like(source)
            counts = torch.empty((E,), dtype=torch.int32, device=dev)
            start = torch.npu.Event(enable_timing=True)
            finish = torch.npu.Event(enable_timing=True)
            dist.barrier()
            start.record()
            torch.ops.sglang_dsv41_fused.dispatch(
                source, [w1], [w2], ids[begin:end], [s1], [s2], probs[begin:end],
                name, capacity, 10.0, WORLD, active[begin:end], out, counts,
            )
            finish.record()
            finish.synchronize()
            assert counts.cpu().tolist() == expected
            value = out.cpu()
            assert torch.isfinite(value).all()
            if len(value):
                assert torch.count_nonzero(value[:, :4]) == len(value) * 4
                assert torch.count_nonzero(value[:, 4:]) == 0
            return value, counts.cpu(), start.elapsed_time(finish)

        first, first_counts, first_ms = run_piece(0, QUALIFIED_ROWS)
        tail, tail_counts, tail_ms = run_piece(QUALIFIED_ROWS, ROWS)
        reference = torch.cat((first, tail), dim=0)
        reference_sha = hashlib.sha256(reference.view(torch.uint16).contiguous().numpy().tobytes()).hexdigest()
        (args.output / f"rank{rank}-reference.json").write_text(json.dumps({
            "rank": rank, "source_rows": m, "reference_sha256": reference_sha,
            "local_expert_counts": (first_counts + tail_counts).tolist(),
        }) + "\n")
        full, full_counts, full_ms = run_piece(0, ROWS)
        assert torch.equal(full_counts, first_counts + tail_counts)
        maximum_difference = float((full.float() - reference.float()).abs().max()) if m else 0.0
        report = {"rank": rank, "source_rows": m, "reference_sha256": reference_sha,
                  "equal_bf16": torch.equal(full, reference), "max_abs": maximum_difference,
                  "local_expert_counts_exact": True,
                  "device_ms_diagnostic": {"split_first": first_ms, "split_tail": tail_ms, "full": full_ms}}
        (args.output / f"rank{rank}.json").write_text(json.dumps(report) + "\n")
        assert report["equal_bf16"], report
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
