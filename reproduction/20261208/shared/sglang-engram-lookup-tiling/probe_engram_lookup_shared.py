"""Compare large Engram lookups with one reader and 16 concurrent UVA readers."""

import ctypes
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch_npu
import triton

from engram_lookup_rowloop import gather_rowloop
from engram_npu_uva import AlignedSharedMapping, _acl, register_host
from engram_npu_uva_kernel import _gather_int8_e8m0


WIDTH, GROUP, CHUNK = 256, 32, 1 << 20
TABLE_ROWS, LOOKUPS = 2 * CHUNK, 196_608
REPEATS = 8


def compare(reference, candidate, rank, ids, base, output, concurrent):
    active = concurrent or rank == 0
    different = False
    if active:
        reference(ids, base)
        candidate(ids, output)
        torch.npu.synchronize()
        different = not torch.equal(base.view(torch.int16), output.view(torch.int16))
    errors = torch.tensor([int(different)], dtype=torch.int32, device="cpu")
    dist.all_reduce(errors)
    if errors.item():
        raise ValueError("Large Engram lookups differ at the BF16 bit level")

    timing = [[], []]
    for arm in (0, 1, 1, 0):
        dist.barrier()
        if active:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            fn, result = (reference, base) if arm == 0 else (candidate, output)
            start.record()
            for _ in range(REPEATS):
                fn(ids, result)
            end.record()
            end.synchronize()
            timing[arm].append(start.elapsed_time(end) / REPEATS)
        dist.barrier()
    return None if not active else {
        "rank": rank, "concurrent": concurrent, "lookups": LOOKUPS, "bitwise_equal": True,
        "stream_ms": [median(arm) for arm in timing], "abba_stream_ms": timing,
    }


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    assert dist.get_world_size() == 16

    tablefile = Path("/output/engram-shared.mem")
    nbytes = TABLE_ROWS * (WIDTH + WIDTH // GROUP)
    if rank == 0:
        with tablefile.open("xb") as stream:
            stream.truncate(nbytes)
    dist.barrier()
    fd = os.open(tablefile, os.O_RDWR)
    mapping = AlignedSharedMapping(fd, nbytes)
    table = mapping.bytes
    boundary = TABLE_ROWS * WIDTH
    if rank == 0:
        rng = torch.Generator().manual_seed(1901)
        table[:boundary].random_(0, 256, generator=rng)
        table[boundary:].random_(106, 135, generator=rng)
        table[boundary:boundary + 2] = torch.tensor([0, 255], dtype=torch.uint8)
    dist.barrier()
    address = register_host(table)
    starts = range(0, TABLE_ROWS, CHUNK)
    codes = torch.tensor([address + r * WIDTH for r in starts], dtype=torch.int64, device=device)
    scales = torch.tensor([address + boundary + r * (WIDTH // GROUP) for r in starts],
                          dtype=torch.int64, device=device)
    base = torch.empty((LOOKUPS, WIDTH), dtype=torch.bfloat16, device=device)
    output = torch.empty_like(base)

    def reference(ids, result):
        _gather_int8_e8m0[(LOOKUPS,)](
            codes, scales, ids, result, TABLE_ROWS, WIDTH, GROUP, CHUNK, num_warps=4,
        )

    def candidate(ids, result):
        gather_rowloop[(triton.cdiv(LOOKUPS, 4),)](
            codes, scales, ids, result, TABLE_ROWS, LOOKUPS, WIDTH, GROUP, CHUNK, 4, num_warps=4,
        )

    try:
        rng = torch.Generator().manual_seed(2903 + rank)
        for layout in ("uniform", "hot"):
            if layout == "uniform":
                ids = torch.randint(TABLE_ROWS, (LOOKUPS,), generator=rng)
            else:
                ids = torch.randint(64, (LOOKUPS,), generator=rng) * (TABLE_ROWS // 64)
            ids[:6] = torch.tensor([-1, TABLE_ROWS, CHUNK - 1, CHUNK, TABLE_ROWS - 1, 0])
            ids = ids.to(device)
            for concurrent in (False, True):
                result = compare(reference, candidate, rank, ids, base, output, concurrent)
                if result is not None:
                    result.update(layout=layout, shared_table_bytes=nbytes)
                    print(json.dumps(result), flush=True)
    finally:
        torch.npu.synchronize()
        status = _acl().aclrtHostUnregister(ctypes.c_void_p(table.data_ptr()))
        os.close(fd)
        if status:
            raise RuntimeError(f"aclrtHostUnregister rc={status}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
