"""Attribute preparation cost and compare two exact bitmap writers in isolation."""

import json
import statistics

import torch
import torch_npu
import triton

from sglang_qli_candidate_bitmap import _count_bitmap_tiles, _pack_bitmap_tiles, _write_row_bits
from sglang_qli_candidate_compaction import compact_candidate_blocks


def describe(events):
    return [a.elapsed_time(b) for a,b in zip(events,events[1:])]


def compact(candidate_blocks, visible_keys, key_count, writer):
    rows, candidates_per_row = candidate_blocks.shape
    groups = rows // 4
    width = candidates_per_row * 4
    block_size = 8
    blocks = triton.cdiv(key_count, block_size)
    tile = 512
    tiles = triton.cdiv(blocks, tile)
    device = candidate_blocks.device
    times = [torch.npu.Event(enable_timing=True) for _ in range(6)]
    times[0].record()
    bitmap = torch.zeros((rows, blocks + 1), dtype=torch.int8, device=device)
    counts = torch.empty((groups, tiles), dtype=torch.int32, device=device)
    packed = torch.full((groups, width + 1), -1, dtype=torch.int32, device=device)
    memberships = torch.zeros((groups, width + 1), dtype=torch.int32, device=device)
    times[1].record()
    if writer == "triton":
        _write_row_bits[(rows,)](candidate_blocks, visible_keys, bitmap,
                               candidates_per_row, blocks, block_size, triton.next_power_of_2(candidates_per_row))
    else:
        valid = (candidate_blocks >= 0) & (candidate_blocks < blocks) & (candidate_blocks * block_size < visible_keys[:, None])
        safe = torch.where(valid, candidate_blocks, blocks)
        bitmap.scatter_(1, safe.long(), valid.to(torch.int8))
    times[2].record()
    _count_bitmap_tiles[(groups * tiles,)](bitmap, counts, blocks, tiles, tile)
    times[3].record()
    inclusive = counts.cumsum(dim=-1, dtype=torch.int32)
    offsets = inclusive - counts
    times[4].record()
    _pack_bitmap_tiles[(groups * tiles,)](bitmap, offsets, packed, memberships, blocks, tiles, tile, width)
    times[5].record()
    return packed[:, :width], memberships[:, :width], inclusive[:, -1], times


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    width, count, shared, rows = 2048, 262144, 980, 2048
    p = torch.randperm(count // 8, generator=torch.Generator().manual_seed(24401))
    group = torch.arange(rows // 4)[:, None, None]
    row = torch.arange(4)[None, :, None]
    individual = torch.arange(width-shared)[None,None,:]+shared+row*(width-shared)
    first = torch.arange(shared)[None,None,:].expand(rows//4,4,shared)
    offsets = torch.cat((first,individual.expand(rows//4,-1,-1)),dim=-1)
    ids = p[(offsets+13*group)%p.numel()].reshape(rows,width).int()
    ids[::17,:5]=-1; ids[::17,5]=ids[::17,6]
    visible = torch.arange(253953,256001,dtype=torch.int32)
    visible[0]=0
    reference = compact_candidate_blocks(ids,visible,count)
    ids,visible=ids.to("npu:0"),visible.to("npu:0")
    stages=("allocate","write_bitmap","count","scan_counts","pack")
    for writer in ("triton","torch_scatter"):
        packed, membership, sizes, events = compact(ids,visible,count,writer)
        torch.npu.synchronize()
        assert all(torch.equal(x.cpu(),y) for x,y in zip((packed,membership,sizes),reference))
        samples=[]
        del packed,membership,sizes
        for _ in range(5):
            packed,membership,sizes,events = compact(ids,visible,count,writer)
            torch.npu.synchronize()
            samples.append(describe(events))
            del packed,membership,sizes
        medians={n:statistics.median(scores) for n,scores in zip(stages,zip(*samples))}
        print(json.dumps({"bitmap_writer":writer,"exact_membership":True,
                          "stage_ms":medians,"median_total_ms":statistics.median(map(sum,samples))}),flush=True)


if __name__=="__main__":
    main()
