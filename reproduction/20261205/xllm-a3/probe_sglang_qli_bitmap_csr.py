"""Measure exact QLI candidate packing with a native masked select."""

import json
import statistics
import time

import torch
import triton
import triton.language as tl

from sglang_qli_candidate_bitmap import _membership
from sglang_qli_candidate_compaction import compact_candidate_blocks


@triton.jit
def _write_candidate_words(bitmap, words, counts, blocks: tl.constexpr, tiles: tl.constexpr, tile: tl.constexpr):
    pid = tl.program_id(0)
    group, tile_id = pid // tiles, pid % tiles
    positions = tile_id * tile + tl.arange(0, tile)
    membership = _membership(bitmap, group, positions, blocks)
    retain = membership != 0
    encoded = tl.where(retain, (positions << 4) | membership, 0)
    tl.store(words + group * blocks + positions, encoded, positions < blocks)
    tl.store(counts + pid, tl.sum(retain.to(tl.int32), axis=0))


def compact_candidate_words(ids, visible, key_count, events):
    rows, _ = ids.shape
    groups = rows // 4
    block_size, tile = 8, 512
    blocks = triton.cdiv(key_count, block_size)
    tiles = triton.cdiv(blocks, tile)

    events[0].record()
    bitmap = torch.zeros((rows, blocks + 1), dtype=torch.int8, device=ids.device)
    valid = (ids >= 0) & (ids < blocks) & (ids * block_size < visible[:, None])
    safe = torch.where(valid, ids, blocks).long()
    bitmap.scatter_(1, safe, valid.to(torch.int8))
    events[1].record()
    words = torch.empty((groups, blocks), dtype=torch.int32, device=ids.device)
    counts = torch.empty((groups, tiles), dtype=torch.int32, device=ids.device)
    _write_candidate_words[(groups * tiles,)](bitmap, words, counts, blocks, tiles, tile)
    events[2].record()
    flat = words.reshape(-1)
    csr_words = torch.masked_select(flat, flat != 0)
    events[3].record()
    group_ends = counts.sum(dim=-1, dtype=torch.int32).cumsum(dim=0, dtype=torch.int32)
    events[4].record()
    return csr_words, group_ends


def check(ids, visible, key_count):
    packed, memberships, sizes = compact_candidate_blocks(ids, visible, key_count)
    reference = ((packed << 4) | memberships)[memberships != 0]
    expected_ends = sizes.cumsum(dim=0)
    inputs = ids.npu(), visible.npu(), key_count
    samples = []
    retained_peak = None
    for i in range(7):
        events = [torch.npu.Event(enable_timing=True) for _ in range(5)]
        if i == 2:
            allocated = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
        wall_start = time.monotonic()
        csr_words, group_ends = compact_candidate_words(*inputs, events)
        torch.npu.synchronize()
        wall_elapsed = (time.monotonic() - wall_start) * 1000
        if i == 0:
            assert torch.equal(csr_words.cpu(), reference)
            assert torch.equal(group_ends.cpu(), expected_ends)
        if i >= 2:
            elapsed = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
            samples.append([*elapsed, events[0].elapsed_time(events[-1]), wall_elapsed])
        del csr_words, group_ends
    if samples:
        retained_peak = torch.npu.max_memory_allocated() - allocated
    names = ("bitmap", "write_words", "masked_select", "group_offsets", "device_total", "wall_total")
    return {
        "rows": ids.shape[0], "keys": key_count, "candidates_per_row": ids.shape[1],
        "exact_membership_and_order": True, "packed_words": reference.numel(),
        "peak_extra_bytes": retained_peak,
        "median_ms": {name: statistics.median(scores) for name, scores in zip(names, zip(*samples))},
    }


def main():
    import torch_npu  # Registers the device and tensor methods.

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    tiny = torch.tensor([
        [0, 1, 1, 5, -1], [5, 4, 7, -1, 0], [3, 6, 6, 11, -1], [4, 3, 2, 2, 11],
        [-1, -1, -1, -1, -1], [-1, 7, -1, -1, -1], [4, -1, 5, -1, 3], [1, 2, 5, 6, 7],
    ], dtype=torch.int32)
    print(json.dumps(check(tiny, torch.tensor([0, 41, 55, 62, 0, 3, 4, 5], dtype=torch.int32), 61)), flush=True)

    width, key_count, shared, rows = 2048, 262144, 980, 2048
    permutation = torch.randperm(key_count // 8, generator=torch.Generator().manual_seed(24401))
    group = torch.arange(rows // 4)[:, None, None]
    row = torch.arange(4)[None, :, None]
    individual = torch.arange(width - shared)[None, None, :] + shared + row * (width - shared)
    common = torch.arange(shared)[None, None, :].expand(rows // 4, 4, shared)
    offsets = torch.cat((common, individual.expand(rows // 4, -1, -1)), dim=-1)
    ids = permutation[(offsets + 13 * group) % permutation.numel()].reshape(rows, width).int()
    ids[::17, :5] = -1
    ids[::17, 5] = ids[::17, 6]
    visible = torch.arange(253953, 256001, dtype=torch.int32)
    visible[0] = 0
    print(json.dumps(check(ids, visible, key_count)), flush=True)


if __name__ == "__main__":
    main()
