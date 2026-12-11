"""Exercise the actual rendered sparse/return helper and shared HCCL buffer views."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import deployed_smla_query_parallel as candidate
from probe_compact_attention_return import load_wo_a, project_output
from probe_local_query_rope import phases, rms, rotate
from probe_prefill_wqb_local_rows import INPUT, load_projection, pack, project
from probe_sparse_prefill_layout import HEAD_DIM, HEADS, LOCAL_ROWS, ROWS, TP_SIZE, make_data, prepare
from probe_sparse_prefill_pipeline import measure, parity


def probe(ops, model, rank, endpoint, ratio, trials):
    index_raw = (model / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(index_raw)["weight_map"]
    raw, scale = load_projection(model, index, 19)
    projected_weights = pack(raw, scale)
    peer = slice(rank * HEADS * HEAD_DIM, (rank + 1) * HEADS * HEAD_DIM)
    head_weights = pack(raw[peer], scale[peer])
    local_wo_a = load_wo_a(model, index, rank)
    wo_a = local_wo_a.view(2048, 4096)
    device = wo_a.device
    assert candidate.COMPACT_ENABLED and wo_a.is_contiguous()
    assert torch_npu.get_npu_format(wo_a) in (0, 2)
    first = rank * LOCAL_ROWS
    local = slice(first, first + LOCAL_ROWS)
    inputs = torch.randn((ROWS, INPUT), generator=torch.Generator().manual_seed(20171017),
                         dtype=torch.bfloat16).to(device)
    sink = torch.linspace(-1, 1, steps=TP_SIZE * HEADS, dtype=torch.float32, device=device)
    norm = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos, sin = phases(endpoint, 64)
    inv_sin = -sin
    args, _ = prepare(ops, make_data(endpoint, ratio, torch.Generator().manual_seed(endpoint + ratio)),
                      sink, LOCAL_ROWS, TP_SIZE * HEADS, endpoint - ROWS + local.stop, ratio)
    plan = {target: args[source] for target, source in (
        ("cu", "cu_seqlens_q"), ("seq", "seqused_ori_kv"), ("cseq", "seqused_cmp_kv"),
        ("residual", "cmp_residual_kv"), ("metadata", "metadata"),
    )}
    control = dict(rank=rank, group=dist.group.WORLD, plans={ratio: plan},
                   workspace=candidate.Workspace(device))
    experiment = {**control, "workspace": candidate.Workspace(device)}

    def inverse(output, rows):
        rotate(output, None, cos[rows], inv_sin[rows], 448)

    def project_q(value, weights, heads, rows):
        query = project(value[rows], weights).view(-1, heads, HEAD_DIM)
        query = rms(query, norm, 1e-20)
        rotate(query, None, cos[rows], sin[rows], 448)
        return query

    def full(value, *, head_exchange=False, workspace=control):
        rows, weights, heads = (slice(None), head_weights, HEADS) if head_exchange else (
            local, projected_weights, TP_SIZE * HEADS)
        query = project_q(value, weights, heads, rows)
        restored = candidate.run(ops, workspace, query, sink, args, local_query=not head_exchange)
        inverse(restored, slice(None))
        return project_output(restored, local_wo_a)

    def compact(value):
        query = project_q(value, projected_weights, TP_SIZE * HEADS, local)
        return candidate.run(ops, experiment, query, sink, args, local_query=True, compact_wo_a=(wo_a, inverse))

    shared = experiment["workspace"]
    first_ref = full(inputs).clone()
    assert parity(compact, inputs, first_ref)["bitwise_equal"]
    compact_only = shared.bytes
    another = torch.npu.Stream(device=device)
    previous = torch.npu.current_stream(device)
    another.wait_stream(previous)
    with torch.npu.stream(another):
        compact_other = compact(-inputs)
    previous.wait_stream(another)
    assert torch.equal(compact_other, full(-inputs))
    expanded_ref = full(inputs, head_exchange=True)
    assert torch.equal(full(inputs, head_exchange=True, workspace=experiment), expanded_ref)
    mixed = shared.bytes
    assert parity(compact, inputs, first_ref)["bitwise_equal"]

    arms = {"full": full, "compact": compact}
    timings = {key: [] for key in arms}
    checks = []
    for value in (inputs, -inputs):
        checks.append(parity(compact, value, full(value)))
    assert all(check["bitwise_equal"] for check in checks)
    for trial in range(trials):
        order = list(arms) if not trial % 2 else list(reversed(arms))
        for label in order:
            timings[label].append(measure(arms[label], inputs))

    return {"rank": rank, "ratio": ratio, "endpoint": endpoint, "checkpoint_index_sha256": sha256(index_raw).hexdigest(),
            "shard_sha256": sha256(Path(candidate.__file__).read_bytes()).hexdigest(),
            "torch_npu": torch_npu.__version__, "compact_only_scratch_bytes": compact_only,
            "expanded_mixed_scratch_bytes": mixed, "after_stream_change": True, "after_scratch_growth": True,
            "parity": checks, "timing": timings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ratio", type=int, choices=(1, 2), default=2)
    parser.add_argument("--endpoint", type=int, default=65536)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP_SIZE and torch.npu.device_count() == TP_SIZE
    torch.npu.set_device(rank)
    torch.npu.init()
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        torch.ops.load_library(str(args.extension))
        with torch.inference_mode():
            result = probe(torch.ops.sglang_v41_a3_g4, Path("/model"), rank, args.endpoint, args.ratio, args.trials)
        Path(args.output, f"rank-{rank}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()
