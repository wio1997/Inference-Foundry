"""Check block packing against independent per-query visibility and time it."""

import argparse
from functools import partial
import json
import statistics

import torch

from sglang_qli_candidate_compaction import compact_candidate_blocks


def reference(row, visible_keys, key_count, block_size):
    return {x for x in row if 0 <= x and x * block_size < min(visible_keys, key_count)}


def check(ids, visible, key_count):
    packed, bits, counts = (x.cpu() for x in compact_candidate_blocks(ids, visible, key_count))
    ids, visible = ids.cpu().tolist(), visible.cpu().tolist()
    for group, count in enumerate(counts.tolist()):
        candidates = packed[group, :count].tolist()
        marks = bits[group, :count].tolist()
        assert candidates == sorted(set(candidates)) and all(marks)
        assert (packed[group, count:] == -1).all() and (bits[group, count:] == 0).all()
        for row in range(4):
            i = group * 4 + row
            actual = {block for block, mask in zip(candidates, marks) if mask & (1 << row)}
            assert actual == reference(ids[i], visible[i], key_count, 8), (group, row)
    return counts


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--npu", action="store_true")
    arg.add_argument("--bitmap", action="store_true")
    arg.add_argument("--tile-size", type=int, default=512)
    args = arg.parse_args()
    use_npu = args.npu
    if args.bitmap:
        from sglang_qli_candidate_bitmap import compact_candidate_blocks_bitmap

        globals()["compact_candidate_blocks"] = partial(compact_candidate_blocks_bitmap, tile=args.tile_size)
    if use_npu:
        import torch_npu

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
    device = "npu:0" if use_npu else "cpu"
    torch.set_num_threads(2)

    tiny = torch.tensor([
        [0, 1, 1, 5, -1], [5, 4, 7, -1, 0], [3, 6, 6, 11, -1], [4, 3, 2, 2, 11],
        [-1, -1, -1, -1, -1], [-1, 7, -1, -1, -1], [4, -1, 5, -1, 3], [1, 2, 5, 6, 7],
    ], dtype=torch.int32, device=device)
    tiny_visible = torch.tensor([0, 41, 55, 62, 0, 3, 4, 5], dtype=torch.int32, device=device)
    assert check(tiny, tiny_visible, 61).tolist() == [6, 0]

    row_count, key_count, width, shared = 2048, 262144, 2048, 980
    p = torch.randperm(key_count // 8, generator=torch.Generator().manual_seed(24401))
    group = torch.arange(row_count // 4)[:, None, None]
    row = torch.arange(4)[None, :, None]
    individual = torch.arange(width - shared)[None, None, :] + shared + row * (width - shared)
    first = torch.arange(shared)[None, None, :].expand(row_count//4, 4, shared)
    offsets = torch.cat((first, individual.expand(row_count//4, -1, -1)), dim=-1)
    ids = p[(offsets + 13 * group) % p.numel()].reshape(row_count, width).to(device, torch.int32)
    ids[::17, :5] = -1
    ids[::17, 5] = ids[::17, 6]
    visible = torch.arange(253953, 256001, dtype=torch.int32, device=device)
    counts = check(ids, visible, key_count)
    assert len(counts) == row_count // 4
    out = {"device":device, "bitmap":args.bitmap, "tile_size":args.tile_size,"large_rows":row_count,"block_count":key_count//8,
           "exact_row_membership":True,"exact_controls":True,
           "average_group_packed_blocks":float(counts.float().mean()),
           "min_group_packed_blocks":int(counts.min()),"max_group_packed_blocks":int(counts.max())}
    if use_npu:
        for _ in range(2):
            compact_candidate_blocks(ids, visible, key_count)
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        samples = []
        for _ in range(5):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            packed = compact_candidate_blocks(ids, visible, key_count)
            end.record()
            torch.npu.synchronize()
            del packed
            samples.append(start.elapsed_time(end))
        out.update({"device_ms_samples":samples,"device_ms_median":statistics.median(samples),
                    "peak_extra_bytes":torch.npu.max_memory_allocated()-before})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
