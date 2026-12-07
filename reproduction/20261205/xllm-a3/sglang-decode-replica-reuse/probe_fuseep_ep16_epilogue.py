"""Compare FuseEP outputs and ACLGraph latency with frozen EP16 routing."""

import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


HIDDEN = 5120
INTERMEDIATE = 2304
LOCAL_EXPERTS = 25
CAPACITY = 1920
REPLAYS = 16


def device_weights(rank, device):
    expert_bias = (torch.arange(LOCAL_EXPERTS, device=device) + rank * LOCAL_EXPERTS) % 13 + 1
    w1 = torch.ones((LOCAL_EXPERTS, HIDDEN, 2 * INTERMEDIATE), dtype=torch.int8, device=device)
    w1[:, :4, :4] = expert_bias.to(torch.int8)[:, None, None]
    w1[:, :4, INTERMEDIATE:INTERMEDIATE + 4] = 3
    w2 = torch.full((LOCAL_EXPERTS, INTERMEDIATE, HIDDEN), 2, dtype=torch.int8, device=device)
    w2[:, :4, :4] = (1 + expert_bias % 5).to(torch.int8)[:, None, None]
    s1 = torch.full((LOCAL_EXPERTS, 2 * INTERMEDIATE), 0.00390625, dtype=torch.float32, device=device)
    s2 = torch.full((LOCAL_EXPERTS, HIDDEN), 0.00390625, dtype=torch.float32, device=device)
    return (
        [torch_npu.npu_format_cast(w1, 29)], [torch_npu.npu_format_cast(w2, 29)],
        [s1.view(torch.int32).to(torch.int64).flatten()], [s2.view(torch.int32).to(torch.int64).flatten()],
    )


def replay_case(rank, device, group_name, weights, case, output):
    own = case["ranks"][rank]
    rows = len(own["ids"])
    ids = torch.tensor(own["ids"], dtype=torch.int32, device=device)
    active = torch.tensor(own["active"], dtype=torch.bool, device=device)
    tokens = torch.arange(rows * HIDDEN, dtype=torch.int32).reshape(rows, HIDDEN)
    x = (((tokens * (rank + 3) + rank) % 31 - 15) / 16).to(device=device, dtype=torch.bfloat16)
    probs = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float32, device=device).expand(rows, 6).contiguous() / 21
    probs *= active[:, None]
    all_counts = Counter(expert for sender in case["ranks"]
                         for row, live in zip(sender["ids"], sender["active"]) if live for expert in row)
    expected = [all_counts[rank * LOCAL_EXPERTS + i] for i in range(LOCAL_EXPERTS)]
    out = torch.zeros_like(x)
    counts = torch.empty(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    w1, w2, s1, s2 = weights

    def dispatch():
        torch.ops.sglang_dsv41_fused.dispatch(
            x, w1, w2, ids, s1, s2, probs, group_name, CAPACITY, 10.0, 16, active, out, counts,
        )

    torch.npu.synchronize()
    for _ in range(3):
        dist.barrier()
        dispatch()
        torch.npu.synchronize()
    reference = out.clone()
    if counts.cpu().tolist() != expected or not bool(torch.isfinite(reference).all()):
        raise ValueError("Invalid eager count or output")
    inactive = ~active
    if bool(reference[inactive].any()) or (bool(active.any()) and not bool(reference[active].any())):
        raise ValueError("Output does not match the active-row mask")

    graph = torch.npu.NPUGraph()
    dist.barrier()
    with torch.npu.graph(graph):
        dispatch()
    for _ in range(3):
        dist.barrier()
        graph.replay()
        torch.npu.synchronize()
    if not torch.equal(out, reference) or counts.cpu().tolist() != expected:
        raise ValueError("Graph output differs from eager output")

    start, finish = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(REPLAYS):
        dist.barrier()
        start.record()
        graph.replay()
        finish.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(finish))
    if not torch.equal(out, reference) or counts.cpu().tolist() != expected:
        raise ValueError("Measured graph changed output or counts")
    raw = out.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    (output / f'rank-{rank:02d}-replay-{case["ordinal"]}-layer-{case["layer"]}.bf16').write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return {"ordinal": case["ordinal"], "layer": case["layer"], "sender_rows": rows,
            "active_sender_rows": sum(own["active"]), "recv_counts": expected,
            "output_sha256": digest, "replay_ms": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routes", "binding", "provider", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 16 and 0 <= rank < 16
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    npu = torch.device("npu", rank)
    torch.ops.load_library(str(args.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() == args.provider.resolve()
    packet = args.routes.read_bytes()
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        name = dist.group.WORLD._get_backend(npu).get_hccl_comm_name(rank)
        weights = device_weights(rank, npu)
        cases = [replay_case(rank, npu, name, weights, case, args.output) for case in json.loads(packet)["cases"]]
        record = {"rank": rank, "world_size": 16, "route_fixture_sha256": hashlib.sha256(packet).hexdigest(),
                  "provider_sha256": hashlib.sha256(args.provider.read_bytes()).hexdigest(), "cases": cases}
        target = args.output / f"rank-{rank:02d}.json"
        pending = target.with_suffix(".json.next")
        pending.write_text(json.dumps(record, indent=2) + "\n")
        pending.replace(target)
    finally:
        dist.destroy_process_group()
