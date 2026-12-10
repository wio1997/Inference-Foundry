"""Check on-device startup relocation with the layer-20 expert map."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from compact_weight_views import (
    COMPACT_PER_RANK, DOWN_SHAPE, FRACTAL_NZ, GATE_UP_SHAPE, ND, OLD_PER_RANK,
    WORLD_SIZE, ExpertSlot, materialize_rank_lists,
)


def make_expert_tensors(rank, device):
    codes = (torch.arange(OLD_PER_RANK, dtype=torch.int32) + rank * OLD_PER_RANK) % 97 + 1

    def fixture(shape, sign):
        weight = torch.zeros((OLD_PER_RANK, *shape), dtype=torch.int8, device=device)
        weight[:, 0, 0] = (sign * codes).to(device)
        weight[:, -1, -1] = (-sign * codes).to(device)
        values = sign * (codes.float().unsqueeze(1) / 128 + torch.arange(shape[-1]).float() / 4096)
        scale = values.view(torch.int32).to(torch.int64).to(device)
        return torch_npu.npu_format_cast(weight, FRACTAL_NZ), scale

    return ExpertSlot(*fixture(GATE_UP_SHAPE, 1), *fixture(DOWN_SHAPE, -1))


def check_remote(weight, scale, shape, old, sign):
    assert torch_npu.get_npu_format(weight) == FRACTAL_NZ
    code = old % 97 + 1
    flat = torch_npu.npu_format_cast(weight, ND).reshape(-1).cpu()
    assert flat[0].item() == sign * code and flat[-1].item() == -sign * code
    assert torch.count_nonzero(flat).item() == 2
    expected = sign * (code / 128 + torch.arange(shape[-1]).float() / 4096)
    assert torch.equal(scale.cpu().view(torch.int32), expected.view(torch.int32))


def run(fixture, output):
    raw = fixture.read_bytes()
    data = json.loads(raw)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch_npu.npu.config.allow_internal_format = True
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    assert dist.get_world_size(group) == WORLD_SIZE
    local = make_expert_tensors(rank, device)
    old_for_compact = data["compact_to_old_slot"]
    expected_lookup = data["old_to_compact_slot"]
    weights, lookup = materialize_rank_lists(local, rank, group, old_for_compact, expected_lookup)
    assert lookup.cpu().tolist() == expected_lookup
    assert all(len(tensors) == COMPACT_PER_RANK for tensors in weights)
    begin = rank * COMPACT_PER_RANK
    received = []
    alias_count = 0
    for index, old in enumerate(old_for_compact[begin:begin + COMPACT_PER_RANK]):
        owner, slot = divmod(old, OLD_PER_RANK)
        gate, gate_scale, down, down_scale = (block[index] for block in weights)
        if owner == rank:
            for view, original in ((gate, local.gate_up), (down, local.down)):
                assert view.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
                assert view.storage_offset() == original.storage_offset() + slot * view.numel()
                alias_count += 1
        else:
            check_remote(gate, gate_scale, GATE_UP_SHAPE, old, 1)
            check_remote(down, down_scale, DOWN_SHAPE, old, -1)
            received.append(old)
    dist.barrier()
    dist.destroy_process_group()
    output.mkdir(exist_ok=True, parents=True)
    result = {"rank": rank, "layer": data["layer"], "fixture_sha256": sha256(raw).hexdigest(),
              "original_nz_views": alias_count, "relocated_old_expert_ids": received}
    path = output / f"rank-{rank:02}.json"
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.fixture, args.output)
