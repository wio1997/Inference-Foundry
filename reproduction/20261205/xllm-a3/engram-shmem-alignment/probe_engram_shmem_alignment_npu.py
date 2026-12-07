"""Check Engram UVA on two differently aligned aliases of one memfd."""

import argparse
import ctypes
import json
import mmap
import os
from statistics import median

import torch

from probe_engram_shmem_alignment import ALIGNMENT, LIBC, PMD_SIZE, mapping, vma_counters


def compare(rows):
    import torch_npu  # noqa: F401
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend
    from engram_npu_uva import _acl, gather, make_pointer_tables, register_host

    if torch.npu.device_count() != 1:
        raise RuntimeError("The comparison requires a single isolated logical NPU")
    torch.npu.set_device(0)
    init_npu_backend()
    torch.set_num_threads(1)

    width = 256
    used_bytes = rows * (width + width // 32)
    size = ((used_bytes + PMD_SIZE - 1) // PMD_SIZE) * PMD_SIZE
    fd = os.memfd_create("task18-engram-uva-alias", os.MFD_CLOEXEC)
    regions = {}
    try:
        os.ftruncate(fd, size)
        for label, skew in (("aligned", 0), ("skewed", ALIGNMENT)):
            regions[label] = mapping(fd, size, skew)
        host_arrays = {label: (ctypes.c_uint8 * size).from_address(region[2])
                       for label, region in regions.items()}
        buffers = {label: torch.frombuffer(mem, dtype=torch.uint8) for label, mem in host_arrays.items()}
        codes = buffers["aligned"][:rows * width].view(torch.int8).reshape(rows, width)
        row_pattern = (torch.arange(rows).remainder(127) - 63).to(torch.int8)
        codes.copy_(row_pattern[:, None])
        buffers["aligned"][rows * width:used_bytes].fill_(127)
        for offset in range(0, used_bytes, mmap.PAGESIZE):
            assert host_arrays["aligned"][offset] == host_arrays["skewed"][offset]
        ids_cpu = {
            "random": torch.randint(rows, (8192,), generator=torch.Generator().manual_seed(71931)),
            "clustered": torch.arange(8192) + rows // 4,
        }
        expected = {name: row_pattern.index_select(0, ids).bfloat16() for name, ids in ids_cpu.items()}
        ids_npu = {name: ids.npu() for name, ids in ids_cpu.items()}
        samples = {"aligned": [], "skewed": []}
        for label in ("aligned", "skewed", "skewed", "aligned"):
            buf = buffers[label]
            address = regions[label][2]
            before = vma_counters(address)
            pointer = register_host(buf)
            try:
                after = vma_counters(address)
                weight, scales = make_pointer_tables(pointer, rows, width, ids_npu["random"].device)
                timings = {}
                for workload, ids in ids_npu.items():
                    output = gather(weight, scales, ids, dim=width, total_rows=rows).cpu()
                    assert torch.equal(output, expected[workload][:, None].expand_as(output))
                    times = []
                    for _ in range(8):
                        start = torch.npu.Event(enable_timing=True)
                        end = torch.npu.Event(enable_timing=True)
                        start.record()
                        output = gather(weight, scales, ids, dim=width, total_rows=rows)
                        end.record()
                        end.synchronize()
                        times.append(start.elapsed_time(end))
                    timings[workload] = {"samples": times, "median_ms": median(times)}
                samples[label].append({"before_registration": before, "after_registration": after,
                                       "timings": timings, "output_exact": True})
            finally:
                torch.npu.synchronize()
                result = _acl().aclrtHostUnregister(buf.data_ptr())
                if result != 0:
                    raise RuntimeError(f"Engram host unregistration failed with status {result}")
        print(json.dumps({"rows": rows, "lookups": 8192, "same_backing": True, "samples": samples}, indent=2))
    finally:
        for base, length, _ in regions.values():
            LIBC.munmap(base, length)
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(1 << 18, 1 << 20, 1 << 24), default=1 << 18)
    args = parser.parse_args()
    compare(args.rows)
