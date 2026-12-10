"""Exercise the SGLang mode-2 adapter using one rank of the frozen layout."""

import json
from pathlib import Path
import sys

import torch
import torch_npu

from compact_weight_views import (
    COMPACT_PER_RANK, DOWN_SHAPE, FRACTAL_NZ, GATE_UP_SHAPE, OLD_PER_RANK,
    ExpertSlot, build_rank_lists, remap_ids,
)


def pack_weight(shape, source_slots):
    tensor = torch.zeros((len(source_slots), *shape), dtype=torch.int8, device="npu:0")
    for i, old_slot in enumerate(source_slots):
        tensor[i, 0, 0] = old_slot % 113 + 1
    return torch_npu.npu_format_cast(tensor, FRACTAL_NZ)


def scale_values(width, source_slots):
    values = torch.tensor([(old_slot + 1) / 4096 for old_slot in source_slots], dtype=torch.float32)
    return values.reshape(-1, 1).expand(-1, width).contiguous()


def main(path):
    torch_npu.npu.config.allow_internal_format = True
    torch.npu.set_device("npu:0")
    cfg = json.loads(path.read_bytes())
    rank = cfg["rank"]
    ids = cfg["compact_to_old_slot"]
    begin = rank * COMPACT_PER_RANK
    selected = ids[begin:begin + COMPACT_PER_RANK]
    local_ids = list(range(rank * OLD_PER_RANK, (rank + 1) * OLD_PER_RANK))

    def mode2_scale(width):
        return scale_values(width, local_ids).view(torch.int32).to(torch.int64).flatten().npu()

    local = ExpertSlot(pack_weight(GATE_UP_SHAPE, local_ids), mode2_scale(GATE_UP_SHAPE[-1]),
                       pack_weight(DOWN_SHAPE, local_ids), mode2_scale(DOWN_SHAPE[-1]))

    def remote_weight(shape, slot):
        tensor = torch.zeros(shape, dtype=torch.int8, device="npu:0")
        tensor[0, 0] = slot % 113 + 1
        return torch_npu.npu_format_cast(tensor, FRACTAL_NZ)

    relocated = {
        slot: ExpertSlot(
            remote_weight(GATE_UP_SHAPE, slot), scale_values(GATE_UP_SHAPE[-1], [slot])[0].npu(),
            remote_weight(DOWN_SHAPE, slot), scale_values(DOWN_SHAPE[-1], [slot])[0].npu(),
        ) for slot in selected if slot not in local_ids
    }
    weights, lookup = build_rank_lists(local, relocated, rank, ids, cfg["old_to_compact_slot"])
    for role, (weight_views, scales) in enumerate(((weights[0], weights[1]), (weights[2], weights[3]))):
        owning_weight = local.gate_up if role == 0 else local.down
        for i, slot in enumerate(selected):
            assert torch_npu.npu_format_cast(weight_views[i], 2)[0, 0].item() == slot % 113 + 1
            assert torch.all(scales[i] == (slot + 1) / 4096).item()
            same_storage = weight_views[i].untyped_storage().data_ptr() == owning_weight.untyped_storage().data_ptr()
            assert same_storage == (slot in local_ids)
    physical = torch.tensor([selected[:6], [-1] * 6], dtype=torch.int32, device="npu:0")
    active = torch.tensor([True, False], dtype=torch.bool, device="npu:0")
    remapped = remap_ids(physical, active, lookup).cpu().tolist()
    assert remapped == [list(range(begin, begin + 6)), [cfg["old_to_compact_slot"][0]] * 6]
    print(json.dumps({"placement_sha256": cfg["placement_sha256"], "layer": cfg["layer"], "rank": rank,
                      "alias_weights_checked": 2 * (COMPACT_PER_RANK - len(relocated)),
                      "relocated_weights_checked": 2 * len(relocated),
                      "scale_vectors_checked": 2 * COMPACT_PER_RANK,
                      "active_and_padded_routes_checked": 12}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
