"""Time exact UVA lookup against the current one-row kernel on one 910C."""

import ctypes
import json
import os
from statistics import median

import torch
import torch_npu
import triton

from engram_lookup_tiled import gather_tiled
from engram_npu_uva import AlignedSharedMapping, _acl, register_host
from engram_npu_uva_kernel import _gather_int8_e8m0


WIDTH, GROUP, CHUNK = 256, 32, 4096
TABLE_ROWS = 262_144


def test_shape(count, layout, device, reference, candidate, rng):
    if layout == "hot":
        ids = torch.randint(64, (count,), generator=rng) * (TABLE_ROWS // 64)
    else:
        ids = torch.randint(TABLE_ROWS, (count,), generator=rng)
    ids[::311] = -1
    ids[1::751] = TABLE_ROWS
    ids[2::1237] = CHUNK - 1
    ids[3::1831] = CHUNK
    ids[4::1999] = TABLE_ROWS - 1
    ids[5::3001] = 0
    ids = ids.to(device)
    base = torch.empty((count, WIDTH), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(base)

    def run_reference():
        reference(ids, base)

    run_reference()
    arms = []
    repeats = 16
    for tile in (2, 4, 8):
        def run_candidate():
            candidate(ids, out, tile)

        run_candidate()
        torch.npu.synchronize()
        if not torch.equal(base.view(torch.int16), out.view(torch.int16)):
            raise AssertionError(f"Engram payload changed: {count=} {layout=} {tile=}")
        times = [[], []]
        for arm in (0, 1, 1, 0):
            fn = (run_reference, run_candidate)[arm]
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            times[arm].append(start.elapsed_time(end) / repeats)
        arms.append({"tile_rows": tile, "bitwise_equal": True, "abba_stream_ms": times,
                     "stream_ms": [median(arm) for arm in times]})
    return {"count": count, "layout": layout, "results": arms}


@torch.inference_mode()
def main():
    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    rng = torch.Generator().manual_seed(1801)
    nbytes = TABLE_ROWS * (WIDTH + WIDTH // GROUP)
    fd = os.memfd_create("engram-lookup-probe")
    os.ftruncate(fd, nbytes)
    mapping = AlignedSharedMapping(fd, nbytes)
    table = mapping.bytes
    boundary = TABLE_ROWS * WIDTH
    table[:boundary].random_(0, 256, generator=rng)
    table[boundary:].random_(106, 135, generator=rng)
    table[boundary:boundary + 2] = torch.tensor([0, 255], dtype=torch.uint8)
    address = register_host(table)
    try:
        starts = range(0, TABLE_ROWS, CHUNK)
        codes = torch.tensor([address + r * WIDTH for r in starts], dtype=torch.int64, device=device)
        scales = torch.tensor([address + boundary + r * (WIDTH // GROUP) for r in starts],
                              dtype=torch.int64, device=device)

        def reference(ids, out):
            _gather_int8_e8m0[(ids.numel(),)](
                codes, scales, ids, out, TABLE_ROWS, WIDTH, GROUP, CHUNK, num_warps=4,
            )

        def candidate(ids, out, tile):
            gather_tiled[(triton.cdiv(ids.numel(), tile),)](
                codes, scales, ids, out, TABLE_ROWS, ids.numel(), WIDTH, GROUP, CHUNK, tile, num_warps=4,
            )

        for n in (5, 512, 8193, 32768):
            for layout in ("uniform", "hot"):
                result = test_shape(n, layout, device, reference, candidate, rng)
                print(json.dumps({"width": WIDTH, "rows": TABLE_ROWS, "mapped_bytes": nbytes, **result}), flush=True)
    finally:
        torch.npu.synchronize()
        status = _acl().aclrtHostUnregister(ctypes.c_void_p(table.data_ptr()))
        os.close(fd)
        if status:
            raise RuntimeError(f"aclrtHostUnregister rc={status}")


if __name__ == "__main__":
    main()
