"""Observe two virtual aliases of the same locally allocated Engram-like memfd."""

import ctypes
import json
import mmap
import os
from pathlib import Path
import re


PMD_SIZE = 2 * 1024 ** 2
ALIGNMENT = 64 * 1024
MAP_FIXED = 0x10
FAILED = ctypes.c_void_p(-1).value
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64)
LIBC.mmap.restype = ctypes.c_void_p
LIBC.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
LIBC.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)


def mapping(fd, size, skew):
    reservation_size = size + 2 * PMD_SIZE
    base = LIBC.mmap(None, reservation_size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    if base == FAILED:
        raise OSError(ctypes.get_errno(), "reserve private address space")
    aligned = ((base + PMD_SIZE - 1) // PMD_SIZE) * PMD_SIZE + skew
    mapped = LIBC.mmap(aligned, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, fd, 0)
    if mapped != aligned:
        error = ctypes.get_errno()
        LIBC.munmap(base, reservation_size)
        raise OSError(error, "map the process-owned reservation")
    if LIBC.madvise(aligned, size, mmap.MADV_HUGEPAGE):
        error = ctypes.get_errno()
        LIBC.munmap(base, reservation_size)
        raise OSError(error, "request transparent large pages")
    return base, reservation_size, aligned


def vma_counters(address):
    fields = {"Size", "Rss", "KernelPageSize", "MMUPageSize", "AnonHugePages",
              "ShmemPmdMapped", "FilePmdMapped", "THPeligible", "VmFlags"}
    values = {}
    active = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        header = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
        if header:
            if active:
                break
            active = int(header[1], 16) <= address < int(header[2], 16)
        elif active:
            key, _, value = line.partition(":")
            if key in fields:
                values[key] = value.strip()
    if not values:
        raise RuntimeError("Mapping was not found")
    return values


def probe():
    fd = os.memfd_create("task18-engram-alignment-probe", os.MFD_CLOEXEC)
    regions = []
    size = 16 * 1024 ** 2
    try:
        os.ftruncate(fd, size)
        for skew in (0, ALIGNMENT):
            regions.append(mapping(fd, size, skew))
        first = (ctypes.c_uint8 * size).from_address(regions[0][2])
        second = (ctypes.c_uint8 * size).from_address(regions[1][2])
        for pos in range(0, size, mmap.PAGESIZE):
            first[pos] = 117
        assert all(second[pos] == 117 for pos in range(0, size, mmap.PAGESIZE))
        return {
            "page_size": mmap.PAGESIZE,
            "policy": Path("/sys/kernel/mm/transparent_hugepage/shmem_enabled").read_text().strip(),
            "backing_pages_shared": True,
            "aligned": vma_counters(regions[0][2]),
            "skewed": vma_counters(regions[1][2]),
        }
    finally:
        for base, total, _ in regions:
            LIBC.munmap(base, total)
        os.close(fd)


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
