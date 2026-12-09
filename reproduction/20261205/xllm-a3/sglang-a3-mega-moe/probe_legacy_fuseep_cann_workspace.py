"""Test the retained dispatch binding at the model startup geometry on EP16."""

from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import torch
import torch.distributed as dist
import torch_npu

from probe_fuseep_ep16_epilogue import HIDDEN, LOCAL_EXPERTS, device_weights


def main():
    binding, provider, capacity, output = sys.argv[1:]
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.npu.device_count() == 16
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    torch_npu.npu.config.allow_internal_format = True
    torch.ops.load_library(binding)
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == Path(provider).resolve()
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        ready = torch.ones(1, dtype=torch.int32, device=device)
        dist.all_reduce(ready)
        assert ready.item() == 16
        group = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        rows, topk, experts = 24, 6, 400
        shape = rows, topk
        route_ids = torch.arange(rows * topk, dtype=torch.int32).reshape(shape)
        ids = ((route_ids * 17 + rank * 31) % experts).to(device)
        probs = torch.full(shape, 1 / topk, dtype=torch.float32, device=device)
        hidden = torch.ones((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        active = torch.ones(rows, dtype=torch.bool, device=device)
        counts = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        output_tensor = torch.zeros_like(hidden)
        w1, w2, s1, s2 = device_weights(rank, device)
        expected = Counter(
            (index * 17 + sender * 31) % experts
            for sender in range(16) for index in range(rows * topk)
        )
        record = {"rank": rank, "rows": rows, "receive_capacity": int(capacity), "world": 16}
        try:
            torch.ops.sglang_dsv41_fused.dispatch(
                hidden, w1, w2, ids, s1, s2, probs, group, int(capacity), 10.0, 16, active,
                output_tensor, counts,
            )
            torch.npu.synchronize()
            wanted = [expected[rank * LOCAL_EXPERTS + i] for i in range(LOCAL_EXPERTS)]
            assert counts.cpu().tolist() == wanted
            result = output_tensor.cpu().contiguous()
            assert torch.isfinite(result).all() and result.count_nonzero()
            record["dispatch"] = "passed"
            record["output_sha256"] = sha256(result.view(torch.uint8).numpy().tobytes()).hexdigest()
        except RuntimeError as exc:
            error = str(exc)
            record["dispatch"] = "failed"
            record["error"] = error.splitlines()[0][:700]
            allocation = re.search(r"Tried to allocate ([\d.]+) (\w+)", error)
            if allocation:
                record["workspace_reported"] = [float(allocation.group(1)), allocation.group(2)]
        path = Path(output) / f"rank-{rank:02d}.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
